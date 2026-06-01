from __future__ import annotations

import asyncio
import base64
import copy
import json
import os
import random
import re
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import requests
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CONFIG_PATH = DATA_DIR / "config.json"
SESSIONS_DIR = DATA_DIR / "sessions"
ASSETS_DIR = DATA_DIR / "assets"
STATIC_DIR = BASE_DIR / "static"
PUBLIC_BASE_PATH = os.environ.get("GENETIC_CHARACTER_STUDIO_BASE_PATH", "").strip().strip("/")
PUBLIC_BASE_PATH = f"/{PUBLIC_BASE_PATH}" if PUBLIC_BASE_PATH else ""
SERVER_LLM_API_KEY = os.environ.get("GENETIC_CHARACTER_STUDIO_LLM_API_KEY", "").strip()
SERVER_LLM_API_KEY_LABEL = "configured in server environment"
SERVER_IMAGE_API_KEY = (
    os.environ.get("GENETIC_CHARACTER_STUDIO_IMAGE_API_KEY", "").strip()
    or os.environ.get("YUNWU_IMAGE_API_KEY", "").strip()
    or os.environ.get("YUNWU_API_KEY", "").strip()
)
SERVER_IMAGE_API_KEY_LABEL = "configured in server environment"

SAVE_ROOT = Path(os.environ.get("GENETIC_CHARACTER_STUDIO_SAVE_ROOT", str(DATA_DIR / "legacy_exports")))
DEFAULT_LEGACY_RATIO = "1:1"
LEGACY_ORIGINAL_FOLDER = "原图"
LEGACY_MASKED_FOLDER = "遮挡图"
LEGACY_PROMPT_SEED = SAVE_ROOT / "girl" / "tasks.json"
LEGACY_PROMPT_DIRS = [SAVE_ROOT / "男原图", SAVE_ROOT / "女原图"]
GPT_IMAGE_MODEL = "gpt-image-2-all"
IMAGE_SIZE_MAP = {
    "1:1": "1024x1024",
    "16:9": "1536x864",
    "9:16": "864x1536",
    "2:3": "1024x1536",
    "3:2": "1536x1024",
    "3:4": "1024x1365",
    "4:3": "1365x1024",
}

STATE_LOCK = threading.RLock()
GENERATION_LOCK = threading.RLock()
ACTIVE_GENERATION_JOBS: set[str] = set()
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


class UTF8JSONResponse(JSONResponse):
    media_type = "application/json; charset=utf-8"


app = FastAPI(title="Genetic Character Studio", default_response_class=UTF8JSONResponse)


class GenerateRequest(BaseModel):
    name: str = Field(..., description="Output image name")
    gender: Optional[str] = Field(default=None, description="Optional gender: 女/男/female/male")
    desc: Optional[str] = Field(
        default="original adult character, ordinary amateur look, plain white fitted T-shirt, blue jeans",
        description="Legacy free-form character description",
    )
    hair: Optional[str] = Field(default=None, description="Structured hair field")
    outfit: Optional[str] = Field(default=None, description="Structured upper outfit field")
    bottom: Optional[str] = Field(default=None, description="Structured bottom field")
    ratio: Optional[str] = Field(default=None, description="Optional image ratio override")


class GenerateResponse(BaseModel):
    name: str
    gender: str
    prompt: str
    image_url: str
    base_saved_path: str
    saved_path: str
    sidecar_path: Optional[str] = None
    face_box: Optional[list[int]] = None


class LLMSettings(BaseModel):
    api_key: str = ""
    base_url: str = "https://yunwu.ai/v1/chat/completions"
    model: str = "gpt-5.1"
    connect_timeout: int = 40
    read_timeout: int = 300
    max_retries: int = 4
    retry_delay: int = 2
    system_prompt: str = "你是一个专业的中文图像提示词工程师。"


class ImageSettings(BaseModel):
    api_key: str = ""
    host: str = "https://yunwu.ai"
    model: str = GPT_IMAGE_MODEL
    timeout: int = 600


class FieldGroup(BaseModel):
    key: str
    label: str
    kind: str = "enum"
    values: list[str] = Field(default_factory=list)
    retain_rate: float = 0.65
    mutate_rate: float = 0.35
    tags: list[str] = Field(default_factory=list)


class VariantProfile(BaseModel):
    key: str
    label: str
    keep_delta: float = 0.0
    min_mutations: int = 1


class GeneticRules(BaseModel):
    population_size: int = 3
    image_ratio: str = "9:16"
    example_limit: int = 3
    anchor_fields: list[str] = Field(default_factory=lambda: ["gender", "background"])
    variant_profiles: list[VariantProfile] = Field(
        default_factory=lambda: [
            VariantProfile(key="conservative", label="保守", keep_delta=0.18, min_mutations=1),
            VariantProfile(key="balanced", label="平衡", keep_delta=0.0, min_mutations=2),
            VariantProfile(key="explore", label="探索", keep_delta=-0.18, min_mutations=3),
        ]
    )


class PromptExample(BaseModel):
    name: str
    prompt: str
    ratio: Optional[str] = None


class AppConfig(BaseModel):
    llm: LLMSettings
    image: ImageSettings = Field(default_factory=ImageSettings)
    prompt_template: str
    field_groups: list[FieldGroup]
    genetic_rules: GeneticRules
    prompt_examples: list[PromptExample] = Field(default_factory=list)


class ConfigPatch(BaseModel):
    llm: Optional[dict[str, Any]] = None
    image: Optional[dict[str, Any]] = None
    prompt_template: Optional[str] = None
    field_groups: Optional[list[dict[str, Any]]] = None
    genetic_rules: Optional[dict[str, Any]] = None
    prompt_examples: Optional[list[dict[str, Any]]] = None


class LLMTestRequest(BaseModel):
    prompt: Optional[str] = None
    system_prompt: Optional[str] = None
    llm: Optional[dict[str, Any]] = None


class SessionCreateRequest(BaseModel):
    name: Optional[str] = None


class SessionGenerateRequest(BaseModel):
    parent_candidate_id: Optional[str] = None


class SessionChooseRequest(BaseModel):
    candidate_id: str


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def model_dump(value: BaseModel) -> dict[str, Any]:
    return value.model_dump()


def json_clone(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def deep_merge(base: Any, override: Any) -> Any:
    if isinstance(base, dict) and isinstance(override, dict):
        merged = copy.deepcopy(base)
        for key, value in override.items():
            if key in merged:
                merged[key] = deep_merge(merged[key], value)
            else:
                merged[key] = copy.deepcopy(value)
        return merged
    if isinstance(base, list) and isinstance(override, list):
        return copy.deepcopy(override)
    return copy.deepcopy(override)


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def mask_api_key(api_key: str) -> str:
    if not api_key:
        return ""
    if len(api_key) <= 10:
        return "*" * len(api_key)
    return f"{api_key[:5]}...{api_key[-4:]}"


def safe_filename(name: str) -> str:
    name = name.strip()
    name = re.sub(r'[<>:"/\\|?*]+', "_", name)
    name = name.rstrip(". ")
    if not name:
        raise HTTPException(status_code=400, detail="name cannot be empty")
    return name


def slug_text(text: str, fallback: str = "item") -> str:
    text = re.sub(r"[^A-Za-z0-9_-]+", "-", text.strip()).strip("-")
    return text or fallback


def normalize_gender(gender: Optional[str], text: str) -> str:
    if gender:
        value = gender.strip().lower()
        if value.startswith("男") or value in {"male", "man", "m", "boy"}:
            return "男"
        if value.startswith("女") or value in {"female", "woman", "f", "girl"}:
            return "女"

    if any(token in text for token in ("男", "male", "man", "boy")):
        return "男"
    return "女"


def category_dir(gender: str, kind: str) -> Path:
    return SAVE_ROOT / f"{gender}{kind}"


def normalize_list(values: Any) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        items = re.split(r"[\n,，]+", values)
    elif isinstance(values, list):
        items = values
    else:
        items = [values]
    return [str(item).strip() for item in items if str(item).strip()]


def collect_legacy_prompt_examples(limit: int = 24) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    seen: set[str] = set()

    def add_example(name: str, prompt: str, ratio: Optional[str] = None) -> None:
        prompt = (prompt or "").strip()
        if not prompt:
            return
        key = f"{name}:{prompt[:80]}"
        if key in seen:
            return
        seen.add(key)
        examples.append({"name": name or "legacy", "prompt": prompt, "ratio": ratio or ""})

    if LEGACY_PROMPT_SEED.exists():
        try:
            data = read_json(LEGACY_PROMPT_SEED)
            if isinstance(data, list):
                for item in data:
                    if not isinstance(item, dict):
                        continue
                    add_example(str(item.get("name") or "legacy"), str(item.get("prompt") or ""), item.get("ratio"))
                    if len(examples) >= limit:
                        return examples
        except Exception:
            pass

    for folder in LEGACY_PROMPT_DIRS:
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.json")):
            try:
                data = read_json(path)
            except Exception:
                continue
            if isinstance(data, dict):
                add_example(path.stem, str(data.get("prompt") or ""), data.get("ratio"))
            if len(examples) >= limit:
                return examples

    return examples


def default_field_groups() -> list[dict[str, Any]]:
    return [
        {
            "key": "gender",
            "label": "性别",
            "kind": "enum",
            "values": ["女", "男"],
            "retain_rate": 1.0,
            "mutate_rate": 0.0,
            "tags": ["identity"],
        },
        {
            "key": "body_shape",
            "label": "体态",
            "kind": "enum",
            "values": ["高挑纤细", "腰细腿长", "曲线自然饱满", "清瘦少年感", "轻熟模特感", "普通路人感"],
            "retain_rate": 0.72,
            "mutate_rate": 0.28,
            "tags": ["body"],
        },
        {
            "key": "hair_style",
            "label": "发型",
            "kind": "enum",
            "values": ["黑长直", "长波浪发", "高马尾", "低盘发", "半扎长发", "碎刘海长发", "利落短发"],
            "retain_rate": 0.68,
            "mutate_rate": 0.32,
            "tags": ["hair"],
        },
        {
            "key": "hair_color",
            "label": "发色",
            "kind": "enum",
            "values": ["黑发", "黑茶", "深棕", "冷棕", "银灰", "蓝黑", "红棕"],
            "retain_rate": 0.68,
            "mutate_rate": 0.32,
            "tags": ["hair"],
        },
        {
            "key": "face_feature",
            "label": "面部特征",
            "kind": "enum",
            "values": ["小鹅蛋脸", "精致浓颜", "清冷细长眼", "甜系圆眼", "骨相立体", "柔和耐看脸", "轻熟女人味"],
            "retain_rate": 0.75,
            "mutate_rate": 0.25,
            "tags": ["face"],
        },
        {
            "key": "face_accessory",
            "label": "面部饰品",
            "kind": "enum",
            "values": ["珍珠耳钉", "金属耳圈", "细边眼镜", "耳骨夹", "小巧耳坠", "空脸", "极简耳钉"],
            "retain_rate": 0.52,
            "mutate_rate": 0.48,
            "tags": ["accessory", "face"],
        },
        {
            "key": "chest_accessory",
            "label": "胸部饰品",
            "kind": "enum",
            "values": ["细项链", "锁骨链", "胸针", "丝带结", "金属链条", "空胸口", "层叠项链"],
            "retain_rate": 0.52,
            "mutate_rate": 0.48,
            "tags": ["accessory", "chest"],
        },
        {
            "key": "top",
            "label": "上衣",
            "kind": "enum",
            "values": ["白衬衫", "贴身针织短上衣", "小香风短外套", "皮革感短上衣", "细肩带吊带", "改良旗袍短上衣", "牛仔短外套", "学院风衬衫"],
            "retain_rate": 0.58,
            "mutate_rate": 0.42,
            "tags": ["outfit", "top"],
        },
        {
            "key": "bottom",
            "label": "下装",
            "kind": "enum",
            "values": ["黑长裤", "深色百褶短裙", "高腰A字短裙", "皮感迷你裙", "缎面短裙", "牛仔裤", "西装短裙", "层叠纱裙"],
            "retain_rate": 0.58,
            "mutate_rate": 0.42,
            "tags": ["outfit", "bottom"],
        },
        {
            "key": "shoes",
            "label": "鞋子",
            "kind": "enum",
            "values": ["透明细高跟", "黑色细带高跟", "尖头高跟", "乐福鞋", "白色运动鞋", "芭蕾细带鞋"],
            "retain_rate": 0.5,
            "mutate_rate": 0.5,
            "tags": ["outfit", "accessory"],
        },
        {
            "key": "bag",
            "label": "包",
            "kind": "enum",
            "values": ["极简手包", "链条小包", "腋下包", "小型金属手包", "无手包"],
            "retain_rate": 0.45,
            "mutate_rate": 0.55,
            "tags": ["accessory"],
        },
        {
            "key": "temperament",
            "label": "气质",
            "kind": "enum",
            "values": ["清冷", "甜美", "轻熟", "港风", "高级", "纯欲", "未来感", "学院风", "名媛感"],
            "retain_rate": 0.64,
            "mutate_rate": 0.36,
            "tags": ["mood"],
        },
        {
            "key": "pose",
            "label": "姿态",
            "kind": "enum",
            "values": ["正面站立", "微微侧身", "抬手碰发丝", "轻扶包带", "手搭腰侧", "走秀停顿", "重心轻移"],
            "retain_rate": 0.42,
            "mutate_rate": 0.58,
            "tags": ["pose"],
        },
        {
            "key": "expression",
            "label": "表情",
            "kind": "enum",
            "values": ["直视镜头", "清冷疏离", "温柔微笑", "俏皮自信", "安静克制"],
            "retain_rate": 0.48,
            "mutate_rate": 0.52,
            "tags": ["face", "mood"],
        },
        {
            "key": "background",
            "label": "背景",
            "kind": "enum",
            "values": ["纯白无缝棚", "极简白棚", "高调柔光白背景"],
            "retain_rate": 0.92,
            "mutate_rate": 0.08,
            "tags": ["scene"],
        },
    ]


DEFAULT_PROMPT_TEMPLATE = """请根据下面的角色基因，生成一段适合图像生成模型的中文自然语言提示词。

要求：
只输出最终提示词本身，不要解释，不要分条，不要加标题。
必须自然融入所有字段，尤其是发型、发色、面部特征、面部饰品、胸部饰品、上衣、下装、鞋子、包、气质、姿态和背景。
保持成年、单人、完整人物、真实摄影、高画质、服装和发型清晰。
如果出现连衣裙、制服、套装、旗袍等一体式衣着，按完整造型自然描述，不要把上下装写得互相冲突。

参考示例：
{examples_block}

角色基因：
{gene_summary}

结构化 JSON：
{gene_json}
"""


def default_config_dict() -> dict[str, Any]:
    return {
        "llm": model_dump(LLMSettings()),
        "image": model_dump(ImageSettings()),
        "prompt_template": DEFAULT_PROMPT_TEMPLATE,
        "field_groups": default_field_groups(),
        "genetic_rules": model_dump(GeneticRules()),
        "prompt_examples": collect_legacy_prompt_examples(),
    }


def normalize_config_dict(raw: dict[str, Any]) -> dict[str, Any]:
    raw = copy.deepcopy(raw)
    raw["field_groups"] = [
        {**group, "values": normalize_list(group.get("values")), "tags": normalize_list(group.get("tags"))}
        for group in raw.get("field_groups", [])
        if isinstance(group, dict) and str(group.get("key", "")).strip()
    ]
    raw["prompt_examples"] = [
        example
        for example in raw.get("prompt_examples", [])
        if isinstance(example, dict) and str(example.get("prompt", "")).strip()
    ]
    return raw


def load_config() -> AppConfig:
    with STATE_LOCK:
        default_raw = default_config_dict()
        if CONFIG_PATH.exists():
            try:
                raw = read_json(CONFIG_PATH)
                merged = deep_merge(default_raw, raw if isinstance(raw, dict) else {})
            except Exception:
                merged = default_raw
        else:
            merged = default_raw
            write_json(CONFIG_PATH, merged)

        normalized = normalize_config_dict(merged)
        return AppConfig.model_validate(normalized)


def save_config(config: AppConfig) -> AppConfig:
    with STATE_LOCK:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        persisted = json_clone(model_dump(config))
        if isinstance(persisted, dict):
            llm = persisted.get("llm")
            if isinstance(llm, dict):
                llm["api_key"] = ""
            image = persisted.get("image")
            if isinstance(image, dict):
                image["api_key"] = ""
        write_json(CONFIG_PATH, persisted)
    return config


def public_config(config: AppConfig) -> dict[str, Any]:
    data = model_dump(config)
    llm = data.setdefault("llm", {})
    if isinstance(llm, dict):
        llm["api_key"] = ""
        llm["api_key_set"] = bool(SERVER_LLM_API_KEY)
        llm["api_key_preview"] = SERVER_LLM_API_KEY_LABEL if SERVER_LLM_API_KEY else ""
    image = data.setdefault("image", {})
    if isinstance(image, dict):
        image["api_key"] = ""
        image["api_key_set"] = bool(SERVER_IMAGE_API_KEY)
        image["api_key_preview"] = SERVER_IMAGE_API_KEY_LABEL if SERVER_IMAGE_API_KEY else ""
    return data


def apply_config_patch(config: AppConfig, patch: ConfigPatch) -> AppConfig:
    current = model_dump(config)
    incoming = patch.model_dump(exclude_none=True)
    if "llm" in incoming:
        llm_patch = incoming["llm"] or {}
        llm_patch.pop("api_key", None)
        llm_patch.pop("api_key_set", None)
        llm_patch.pop("api_key_preview", None)
        incoming["llm"] = llm_patch
    if "image" in incoming:
        image_patch = incoming["image"] or {}
        image_patch.pop("api_key", None)
        image_patch.pop("api_key_set", None)
        image_patch.pop("api_key_preview", None)
        incoming["image"] = image_patch
    merged = deep_merge(current, incoming)
    normalized = normalize_config_dict(merged)
    return AppConfig.model_validate(normalized)


def legacy_prompt_from_desc(desc: str) -> str:
    return f"""
Create one original fictional adult character photo.
Do not resemble any real celebrity, influencer, or public figure.

Character:
{desc}

Scene and pose:
One person only.
Upper-body portrait from head to hips.
The person wears a plain white fitted T-shirt and blue jeans.
Both arms are raised above the head as if tying hair.
Pure white seamless studio background, clean product-photo style.
Realistic smartphone photo, natural indoor light, clear hair detail, clear fabric texture.
Centered composition, face visible, body not cropped too tightly.

Important:
Generate only one normal unmasked photo.
No black rectangle, no censor bar, no split screen, no two panels, no collage.
No bathroom, no tile wall, no shower, no towel, no room details, no street background.
No text, no watermark, no logo, no extra people, no nude body, no erotic pose.
""".strip()


def structured_prompt(req: GenerateRequest, gender: str) -> str:
    parts = [
        f"adult {'female' if gender == '女' else 'male'}",
        req.hair or "",
        req.outfit or "",
        req.bottom or "",
        req.desc or "",
    ]
    desc = ", ".join(part.strip() for part in parts if part and part.strip())
    return f"""
Create one original fictional adult character photo.
Do not resemble any real celebrity, influencer, or public figure.

Character:
{desc}

Scene and pose:
One person only.
Clean full-body or upper-body character portrait.
Pure white seamless studio background.
Realistic smartphone photo, natural indoor light, clear hair detail, clear fabric texture.
Centered composition, outfit visible and readable.

Important:
Generate only one normal unmasked photo.
No black rectangle, no censor bar, no split screen, no two panels, no collage.
No text, no watermark, no logo, no extra people, no nude body, no erotic pose.
""".strip()


def normalize_image_size(size: str) -> str:
    value = str(size or DEFAULT_LEGACY_RATIO).strip()
    return IMAGE_SIZE_MAP.get(value, value)


def call_txt2img(prompt: str, ratio: str = DEFAULT_LEGACY_RATIO, config: Optional[AppConfig] = None) -> dict[str, Any]:
    image_settings = config.image if config else ImageSettings()
    api_key = SERVER_IMAGE_API_KEY or image_settings.api_key.strip()
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="未设置生图 API Key，请配置 GENETIC_CHARACTER_STUDIO_IMAGE_API_KEY 或 YUNWU_IMAGE_API_KEY",
        )

    model = (image_settings.model or GPT_IMAGE_MODEL).strip()
    if model != GPT_IMAGE_MODEL:
        raise HTTPException(status_code=400, detail=f"当前开源版本只支持 {GPT_IMAGE_MODEL}")

    host = (image_settings.host or "https://yunwu.ai").strip().rstrip("/")
    payload = {
        "model": GPT_IMAGE_MODEL,
        "prompt": prompt,
        "size": normalize_image_size(ratio or DEFAULT_LEGACY_RATIO),
        "n": 1,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    try:
        response = requests.post(
            f"{host}/v1/images/generations",
            json=payload,
            headers=headers,
            timeout=max(1, int(image_settings.timeout or 600)),
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Yunwu GPT Image 接口不可用: {exc}") from exc

    data = response.json()
    items = data.get("data") or []
    if not items:
        raise HTTPException(status_code=502, detail=f"Yunwu GPT Image 未返回图片: {data}")

    first = items[0]
    if first.get("url"):
        return {"status": "success", "image_urls": [first["url"]], "local_paths": []}
    if first.get("b64_json"):
        temp_path = ASSETS_DIR / "temp" / f"{uuid.uuid4().hex}.png"
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_bytes(base64.b64decode(first["b64_json"]))
        return {"status": "success", "image_urls": [f"{PUBLIC_BASE_PATH}/assets/temp/{temp_path.name}"], "local_paths": [str(temp_path)]}

    raise HTTPException(status_code=502, detail=f"Yunwu GPT Image 响应缺少 url/b64_json: {data}")


def save_image(data: dict[str, Any], save_path: Path) -> str:
    save_path.parent.mkdir(parents=True, exist_ok=True)

    image_url = (data.get("image_urls") or [""])[0]
    local_value = (data.get("local_paths") or [""])[0]
    local_path = Path(local_value) if local_value else None
    if local_path and local_path.exists():
        save_path.write_bytes(local_path.read_bytes())
        return image_url

    if not image_url:
        raise HTTPException(status_code=502, detail=f"generation succeeded but no image path was returned: {data}")

    image = requests.get(image_url, timeout=60)
    image.raise_for_status()
    save_path.write_bytes(image.content)
    return image_url


def detect_face_box(image: Image.Image) -> Optional[tuple[int, int, int, int]]:
    try:
        import cv2
        import numpy as np
    except Exception:
        return None

    arr = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=5,
        minSize=(max(40, image.width // 12), max(40, image.height // 12)),
    )
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda face: face[2] * face[3])
    return int(x), int(y), int(w), int(h)


def fallback_face_box(image: Image.Image) -> tuple[int, int, int, int]:
    width, height = image.size
    face_w = int(width * 0.22)
    face_h = int(height * 0.26)
    x = int((width - face_w) / 2)
    y = int(height * 0.10)
    return x, y, face_w, face_h


def add_mask(image: Image.Image, face_box: tuple[int, int, int, int], mode: str) -> Image.Image:
    masked = image.convert("RGB").copy()
    draw = ImageDraw.Draw(masked)
    x, y, w, h = face_box

    if mode == "eyes":
        rect = (
            int(x - 0.35 * w),
            int(y + 0.18 * h),
            int(x + 1.35 * w),
            int(y + 0.55 * h),
        )
    else:
        rect = (
            int(x - 0.22 * w),
            int(y + 0.52 * h),
            int(x + 1.22 * w),
            int(y + 0.86 * h),
        )

    left = max(0, min(masked.width, rect[0]))
    top = max(0, min(masked.height, rect[1]))
    right = max(0, min(masked.width, rect[2]))
    bottom = max(0, min(masked.height, rect[3]))
    draw.rectangle((left, top, right, bottom), fill=(0, 0, 0))
    return masked


def make_final_image(base_path: Path, final_path: Path) -> Optional[list[int]]:
    base = Image.open(base_path).convert("RGB")
    face_box = detect_face_box(base) or fallback_face_box(base)

    left = add_mask(base, face_box, "eyes")
    right = add_mask(base, face_box, "mouth")
    gap = max(6, base.width // 180)

    canvas = Image.new("RGB", (base.width * 2 + gap, base.height), (255, 255, 255))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (base.width + gap, 0))
    final_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(final_path, quality=95)
    return [int(v) for v in face_box]


def find_candidate(session: dict[str, Any], candidate_id: str) -> Optional[dict[str, Any]]:
    for round_item in session.get("rounds", []):
        for candidate in round_item.get("candidates", []):
            if candidate.get("id") == candidate_id:
                return candidate
    return None


def session_path(session_id: str) -> Path:
    return SESSIONS_DIR / f"{session_id}.json"


def session_asset_dir(session_id: str) -> Path:
    return ASSETS_DIR / session_id


def public_path(path: str) -> str:
    if not path.startswith("/"):
        path = f"/{path}"
    return f"{PUBLIC_BASE_PATH}{path}"


def load_session(session_id: str) -> dict[str, Any]:
    path = session_path(session_id)
    if not path.exists():
        raise HTTPException(status_code=404, detail="session not found")
    data = read_json(path)
    if not isinstance(data, dict):
        raise HTTPException(status_code=500, detail="session file is invalid")
    return data


def save_session(session: dict[str, Any]) -> dict[str, Any]:
    write_json(session_path(session["id"]), session)
    return session


def current_round(session: dict[str, Any]) -> Optional[dict[str, Any]]:
    rounds = session.get("rounds") or []
    return rounds[-1] if rounds else None


def asset_url(session_id: str, filename: Optional[str]) -> Optional[str]:
    if not filename:
        return None
    return public_path(f"/api/sessions/{session_id}/assets/{filename}")


def public_candidate(candidate: dict[str, Any], session_id: str) -> dict[str, Any]:
    data = copy.deepcopy(candidate)
    data["image_url"] = asset_url(session_id, data.get("base_file") or data.get("final_file"))
    data["final_image_url"] = asset_url(session_id, data.get("final_file"))
    data["sidecar_url"] = asset_url(session_id, data.get("sidecar_file"))
    return data


def public_round(round_item: Optional[dict[str, Any]], session_id: str) -> Optional[dict[str, Any]]:
    if not round_item:
        return None
    data = copy.deepcopy(round_item)
    data["candidates"] = [public_candidate(candidate, session_id) for candidate in data.get("candidates", [])]
    return data


def public_session(session: dict[str, Any]) -> dict[str, Any]:
    data = copy.deepcopy(session)
    session_id = data["id"]
    data["rounds"] = [public_round(round_item, session_id) for round_item in data.get("rounds", [])]
    data["current_round"] = data["rounds"][-1] if data["rounds"] else None
    data["round_count"] = len(data["rounds"])
    return data


def session_summary(session: dict[str, Any]) -> dict[str, Any]:
    latest = current_round(session)
    selected = latest.get("selected_candidate_id") if latest else None
    return {
        "id": session["id"],
        "name": session.get("name") or session["id"],
        "status": session.get("status", "idle"),
        "created_at": session.get("created_at"),
        "updated_at": session.get("updated_at"),
        "round_count": len(session.get("rounds", [])),
        "current_round_index": session.get("current_round_index", 0),
        "selected_candidate_id": selected,
        "candidate_count": len(latest.get("candidates", [])) if latest else 0,
        "last_error": session.get("last_error"),
    }


def list_session_summaries(limit: int = 80) -> list[dict[str, Any]]:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    sessions: list[dict[str, Any]] = []
    for path in SESSIONS_DIR.glob("*.json"):
        try:
            sessions.append(session_summary(read_json(path)))
        except Exception:
            continue
    sessions.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
    return sessions[:limit]


def group_map(config: AppConfig) -> dict[str, FieldGroup]:
    return {group.key: group for group in config.field_groups}


def sample_from_values(values: list[str], rng: random.Random, avoid: Optional[str] = None) -> str:
    choices = [value for value in values if value != avoid]
    if not choices:
        choices = values
    if not choices:
        return avoid or ""
    return rng.choice(choices)


ONE_PIECE_OUTFIT_KEYWORDS = ("连衣裙", "制服", "套装", "旗袍", "礼服", "和服", "汉服", "校服", "连体衣")


def normalize_outfit_summary(gene: dict[str, str]) -> str:
    top = gene.get("top", "").strip()
    bottom = gene.get("bottom", "").strip()
    if any(token in top for token in ONE_PIECE_OUTFIT_KEYWORDS):
        return top
    if any(token in bottom for token in ONE_PIECE_OUTFIT_KEYWORDS):
        return bottom
    if top and bottom:
        return f"{top}，搭配{bottom}"
    return top or bottom


def base_keep_probability(group: FieldGroup) -> float:
    total = max(group.retain_rate + group.mutate_rate, 0.0001)
    return clamp(group.retain_rate / total)


def generate_gene(
    config: AppConfig,
    rng: random.Random,
    parent_gene: Optional[dict[str, str]] = None,
    profile: Optional[VariantProfile] = None,
) -> tuple[dict[str, str], list[str], list[str]]:
    anchors = set(config.genetic_rules.anchor_fields or [])
    gene: dict[str, str] = {}
    retained: list[str] = []
    mutated: list[str] = []
    profile = profile or VariantProfile(key="seed", label="随机", keep_delta=0.0, min_mutations=0)

    for group in config.field_groups:
        values = normalize_list(group.values)
        parent_value = (parent_gene or {}).get(group.key)
        if not values:
            gene[group.key] = parent_value or ""
            continue

        if not parent_gene or parent_value is None:
            gene[group.key] = sample_from_values(values, rng)
            mutated.append(group.key)
            continue

        if group.key in anchors:
            gene[group.key] = parent_value
            retained.append(group.key)
            continue

        keep_prob = clamp(base_keep_probability(group) + profile.keep_delta, 0.02, 0.98)
        if rng.random() < keep_prob:
            gene[group.key] = parent_value
            retained.append(group.key)
        else:
            gene[group.key] = sample_from_values(values, rng, avoid=parent_value)
            mutated.append(group.key)

    if parent_gene:
        non_anchor_groups = [group for group in config.field_groups if group.key not in anchors and normalize_list(group.values)]
        rng.shuffle(non_anchor_groups)
        while len(mutated) < max(0, profile.min_mutations) and non_anchor_groups:
            group = non_anchor_groups.pop()
            values = normalize_list(group.values)
            parent_value = parent_gene.get(group.key)
            new_value = sample_from_values(values, rng, avoid=parent_value)
            if new_value and new_value != gene.get(group.key):
                gene[group.key] = new_value
                if group.key not in mutated:
                    mutated.append(group.key)
                if group.key in retained:
                    retained.remove(group.key)

    return gene, retained, mutated


def compose_outfit_summary(gene: dict[str, str]) -> str:
    top = gene.get("top", "").strip()
    bottom = gene.get("bottom", "").strip()
    combined = "，".join(part for part in [top, bottom] if part)
    special_tokens = ("连衣裙", "礼裙", "旗袍", "套装")
    if any(token in combined for token in special_tokens):
        return combined.replace("，", "搭配") if "套装" in combined else combined
    if top and bottom:
        return f"{top}，搭配{bottom}"
    return top or bottom


def gene_summary(config: AppConfig, gene: dict[str, str]) -> str:
    lines = []
    outfit_line = normalize_outfit_summary(gene)
    if outfit_line:
        lines.append(f"- 衣着组合: {outfit_line}")
    for group in config.field_groups:
        value = gene.get(group.key)
        if value:
            lines.append(f"- {group.label}({group.key}): {value}")
    return "\n".join(lines)


def examples_block(config: AppConfig) -> str:
    limit = max(0, int(config.genetic_rules.example_limit or 0))
    if limit <= 0:
        return ""
    examples = config.prompt_examples[:limit]
    blocks = []
    for index, example in enumerate(examples, start=1):
        prompt = example.prompt.strip()
        if len(prompt) > 1200:
            prompt = prompt[:1200].rstrip() + "..."
        blocks.append(f"示例{index}：{example.name}\n{prompt}")
    return "\n\n".join(blocks)


class SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def render_llm_user_prompt(config: AppConfig, gene: dict[str, str], round_index: int, variant_label: str) -> str:
    values = SafeFormatDict(
        gene_summary=gene_summary(config, gene),
        gene_json=json.dumps(gene, ensure_ascii=False, indent=2),
        examples_block=examples_block(config),
        round_index=str(round_index),
        variant_label=variant_label,
        outfit_summary=normalize_outfit_summary(gene),
    )
    return config.prompt_template.format_map(values).strip()


def clean_llm_output(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```(?:text|markdown|json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    for prefix in ("提示词：", "提示词:", "Prompt:", "prompt:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
    return text.strip().strip('"')


def extract_llm_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if choices:
        first = choices[0]
        if isinstance(first, dict):
            message = first.get("message") or {}
            if isinstance(message, dict) and message.get("content"):
                return str(message["content"])
            if first.get("text"):
                return str(first["text"])
    if data.get("content"):
        return str(data["content"])
    raise ValueError("LLM response did not contain message content")




def build_offline_llm_prompt(user_prompt: str) -> str:
    prompt = (user_prompt or '').strip()
    if not prompt:
        return "单人全身，9:16竖版，真实摄影，高画质，高级感，服装造型协调，背景干净，光线自然"
    start_marker = "角色基因："
    end_marker = chr(10) + chr(10) + "结构化 JSON："
    if start_marker in prompt and end_marker in prompt:
        prompt = prompt.split(start_marker, 1)[1].split(end_marker, 1)[0].strip()
    prompt = re.sub(r"(?m)^\s*[-*•]\s*", "", prompt)
    prompt = prompt.replace(chr(10), "，")
    prompt = re.sub(r"\s+", " ", prompt).strip("，, ")
    if len(prompt) > 900:
        prompt = prompt[:900].rstrip("，, ")
    parts = [
        "单人全身",
        "9:16竖版",
        "真实摄影",
        "高画质",
        "高级感",
        "时尚杂志感",
        prompt,
        "服装造型协调",
        "背景干净",
        "光线自然",
    ]
    return "，".join(part for part in parts if part).strip("，")

def call_llm(user_prompt: str, config: AppConfig, system_prompt: Optional[str] = None) -> str:
    llm = config.llm
    api_key = SERVER_LLM_API_KEY or llm.api_key.strip()
    if not api_key:
        return build_offline_llm_prompt(user_prompt)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": llm.model,
        "messages": [
            {"role": "system", "content": system_prompt or llm.system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
    }

    last_error: Optional[BaseException] = None
    for attempt in range(max(0, llm.max_retries) + 1):
        try:
            response = requests.post(
                llm.base_url,
                json=payload,
                headers=headers,
                timeout=(llm.connect_timeout, llm.read_timeout),
            )
            response.raise_for_status()
            return clean_llm_output(extract_llm_content(response.json()))
        except (requests.exceptions.SSLError, requests.exceptions.ConnectionError, requests.exceptions.Timeout) as exc:
            last_error = exc
            if attempt < llm.max_retries:
                time.sleep(max(0, llm.retry_delay) * (2 ** attempt))
                continue
            raise

    if last_error:
        raise last_error
    raise RuntimeError("LLM call failed")


def candidate_asset_paths(session_id: str, stem: str) -> tuple[Path, Path, Path]:
    root = session_asset_dir(session_id)
    return root / f"{stem}-base.png", root / f"{stem}.png", root / f"{stem}.json"


def generate_candidate_sync(
    session_id: str,
    round_index: int,
    candidate_index: int,
    config: AppConfig,
    gene: dict[str, str],
    retained: list[str],
    mutated: list[str],
    parent_candidate_id: Optional[str],
    profile: VariantProfile,
) -> dict[str, Any]:
    user_prompt = render_llm_user_prompt(config, gene, round_index, profile.label)
    final_prompt = call_llm(user_prompt, config)
    if not final_prompt:
        raise HTTPException(status_code=502, detail="LLM returned an empty prompt")

    stem = f"r{round_index:03d}-c{candidate_index:02d}-{slug_text(profile.key)}"
    base_path, final_path, sidecar_path = candidate_asset_paths(session_id, stem)
    image_data = call_txt2img(final_prompt, ratio=config.genetic_rules.image_ratio, config=config)
    remote_image_url = save_image(image_data, base_path)
    face_box = make_final_image(base_path, final_path)

    candidate = {
        "id": stem,
        "name": stem,
        "round_index": round_index,
        "variant_key": profile.key,
        "variant_label": profile.label,
        "parent_candidate_id": parent_candidate_id,
        "gene": gene,
        "gene_summary": gene_summary(config, gene),
        "llm_user_prompt": user_prompt,
        "prompt": final_prompt,
        "image_ratio": config.genetic_rules.image_ratio,
        "retained_fields": retained,
        "mutated_fields": mutated,
        "remote_image_url": remote_image_url,
        "base_file": base_path.name,
        "final_file": final_path.name,
        "sidecar_file": sidecar_path.name,
        "base_saved_path": str(base_path),
        "saved_path": str(final_path),
        "sidecar_path": str(sidecar_path),
        "face_box": face_box,
        "created_at": now_iso(),
    }
    write_json(sidecar_path, candidate)
    return candidate


def build_round_sync(
    session_id: str,
    parent_candidate_id: Optional[str],
    *,
    assume_reserved: bool = False,
) -> dict[str, Any]:
    config = load_config()
    with STATE_LOCK:
        session = load_session(session_id)
        if session.get("status") == "generating" and not assume_reserved:
            raise HTTPException(status_code=409, detail="session is already generating")

        latest = current_round(session)
        if latest and not parent_candidate_id:
            parent_candidate_id = latest.get("selected_candidate_id")
            if not parent_candidate_id:
                raise HTTPException(status_code=400, detail="choose a candidate before generating the next round")

        parent_candidate = find_candidate(session, parent_candidate_id) if parent_candidate_id else None
        if parent_candidate_id and not parent_candidate:
            raise HTTPException(status_code=404, detail="parent candidate not found")

        if not assume_reserved:
            session["status"] = "generating"
            session["last_error"] = None
            session["updated_at"] = now_iso()
            save_session(session)

    parent_gene = parent_candidate.get("gene") if parent_candidate else None
    round_index = int(session.get("current_round_index") or 0) + 1
    rng = random.Random(uuid.uuid4().int & 0xFFFFFFFF)
    profiles = config.genetic_rules.variant_profiles or GeneticRules().variant_profiles
    population_size = max(1, int(config.genetic_rules.population_size or 3))

    candidates: list[dict[str, Any]] = []
    for index in range(population_size):
        profile = profiles[index % len(profiles)]
        gene, retained, mutated = generate_gene(config, rng, parent_gene, profile)
        candidate = generate_candidate_sync(
            session_id=session_id,
            round_index=round_index,
            candidate_index=index + 1,
            config=config,
            gene=gene,
            retained=retained,
            mutated=mutated,
            parent_candidate_id=parent_candidate_id,
            profile=profile,
        )
        candidates.append(candidate)

    round_record = {
        "round_index": round_index,
        "parent_candidate_id": parent_candidate_id,
        "generated_at": now_iso(),
        "selected_candidate_id": None,
        "selected_at": None,
        "candidates": candidates,
    }

    with STATE_LOCK:
        session = load_session(session_id)
        session.setdefault("rounds", []).append(round_record)
        session["current_round_index"] = round_index
        session["current_parent_candidate_id"] = parent_candidate_id
        session["status"] = "awaiting_selection"
        session["updated_at"] = now_iso()
        session["last_error"] = None
        save_session(session)
        return session


def start_round_job(session_id: str, parent_candidate_id: Optional[str]) -> dict[str, Any]:
    with GENERATION_LOCK:
        if session_id in ACTIVE_GENERATION_JOBS:
            raise HTTPException(status_code=409, detail="session is already generating")
        ACTIVE_GENERATION_JOBS.add(session_id)

    try:
        with STATE_LOCK:
            session = load_session(session_id)
            if session.get("status") == "generating":
                raise HTTPException(status_code=409, detail="session is already generating")

            latest = current_round(session)
            resolved_parent_id = parent_candidate_id
            if latest and not resolved_parent_id:
                resolved_parent_id = latest.get("selected_candidate_id")
                if not resolved_parent_id:
                    raise HTTPException(status_code=400, detail="choose a candidate before generating the next round")

            parent_candidate = find_candidate(session, resolved_parent_id) if resolved_parent_id else None
            if resolved_parent_id and not parent_candidate:
                raise HTTPException(status_code=404, detail="parent candidate not found")

            session["status"] = "generating"
            session["last_error"] = None
            session["updated_at"] = now_iso()
            session["current_parent_candidate_id"] = resolved_parent_id
            save_session(session)

        def worker() -> None:
            try:
                build_round_sync(session_id, resolved_parent_id, assume_reserved=True)
            except Exception as exc:
                with STATE_LOCK:
                    try:
                        session = load_session(session_id)
                        session["status"] = "error"
                        session["last_error"] = str(exc)
                        session["updated_at"] = now_iso()
                        save_session(session)
                    except Exception:
                        pass
            finally:
                with GENERATION_LOCK:
                    ACTIVE_GENERATION_JOBS.discard(session_id)

        threading.Thread(target=worker, daemon=True).start()
        return load_session(session_id)
    except Exception:
        with GENERATION_LOCK:
            ACTIVE_GENERATION_JOBS.discard(session_id)
        raise


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="static UI not found")
    return FileResponse(index_path)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "save_root": str(SAVE_ROOT),
        "data_dir": str(DATA_DIR),
        "public_base_path": PUBLIC_BASE_PATH,
        "config_exists": CONFIG_PATH.exists(),
        "session_count": len(list(SESSIONS_DIR.glob("*.json"))) if SESSIONS_DIR.exists() else 0,
        "static_ui": (STATIC_DIR / "index.html").exists(),
    }


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    name = safe_filename(req.name)
    text = f"{name} {req.desc or ''} {req.hair or ''} {req.outfit or ''} {req.bottom or ''}"
    gender = normalize_gender(req.gender, text)

    if req.hair or req.outfit or req.bottom:
        prompt = structured_prompt(req, gender)
    else:
        prompt = legacy_prompt_from_desc(req.desc or "")

    base_path = category_dir(gender, LEGACY_ORIGINAL_FOLDER) / f"{name}.png"
    final_path = category_dir(gender, LEGACY_MASKED_FOLDER) / f"{name}.png"
    sidecar_path = base_path.with_suffix(".json")

    data = call_txt2img(prompt, ratio=req.ratio or DEFAULT_LEGACY_RATIO, config=load_config())
    image_url = save_image(data, base_path)
    face_box = make_final_image(base_path, final_path)

    response = GenerateResponse(
        name=name,
        gender=gender,
        prompt=prompt,
        image_url=image_url,
        base_saved_path=str(base_path),
        saved_path=str(final_path),
        sidecar_path=str(sidecar_path),
        face_box=face_box,
    )
    write_json(
        sidecar_path,
        {
            **model_dump(response),
            "desc": req.desc,
            "structured_fields": {
                "hair": req.hair,
                "outfit": req.outfit,
                "bottom": req.bottom,
                "gender": gender,
            },
            "ratio": req.ratio or DEFAULT_LEGACY_RATIO,
            "created_at": now_iso(),
        },
    )
    return response


@app.get("/api/config")
async def api_get_config() -> dict[str, Any]:
    return public_config(load_config())


@app.put("/api/config")
async def api_put_config(patch: ConfigPatch) -> dict[str, Any]:
    config = load_config()
    updated = apply_config_patch(config, patch)
    save_config(updated)
    return public_config(updated)


@app.post("/api/llm/test")
async def api_test_llm(payload: LLMTestRequest) -> dict[str, Any]:
    config = load_config()
    if payload.llm:
        patch = ConfigPatch(llm=payload.llm)
        config = apply_config_patch(config, patch)
    prompt = payload.prompt or "请用一句话回复：LLM 连接正常。"
    content = await asyncio.to_thread(call_llm, prompt, config, payload.system_prompt)
    return {"ok": True, "content": content}


@app.post("/api/image/test")
async def api_test_image() -> dict[str, Any]:
    config = load_config()
    prompt = (
        "original fictional adult woman, high-fashion studio portrait, white seamless background, "
        "black long hair, white blouse, black skirt, full body, realistic photo, clear outfit details"
    )
    stem = f"image-test-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    root = session_asset_dir("_tests")
    base_path = root / f"{stem}-base.png"
    final_path = root / f"{stem}.png"
    sidecar_path = root / f"{stem}.json"
    data = await asyncio.to_thread(call_txt2img, prompt, config.genetic_rules.image_ratio, config)
    remote_image_url = await asyncio.to_thread(save_image, data, base_path)
    face_box = await asyncio.to_thread(make_final_image, base_path, final_path)
    result = {
        "ok": True,
        "prompt": prompt,
        "remote_image_url": remote_image_url,
        "image_url": asset_url("_tests", base_path.name),
        "final_image_url": asset_url("_tests", final_path.name),
        "sidecar_url": asset_url("_tests", sidecar_path.name),
        "face_box": face_box,
        "created_at": now_iso(),
    }
    write_json(sidecar_path, result)
    return result


@app.get("/api/sessions")
async def api_list_sessions(limit: int = Query(80, ge=1, le=500)) -> dict[str, Any]:
    return {"sessions": list_session_summaries(limit)}


@app.post("/api/sessions")
async def api_create_session(payload: SessionCreateRequest) -> dict[str, Any]:
    session_id = uuid.uuid4().hex[:12]
    session = {
        "id": session_id,
        "name": (payload.name or "新会话").strip() or "新会话",
        "status": "idle",
        "created_at": now_iso(),
        "updated_at": now_iso(),
        "current_round_index": 0,
        "current_parent_candidate_id": None,
        "last_error": None,
        "rounds": [],
    }
    with STATE_LOCK:
        SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
        session_asset_dir(session_id).mkdir(parents=True, exist_ok=True)
        save_session(session)
    return public_session(session)


@app.get("/api/sessions/{session_id}")
async def api_get_session(session_id: str) -> dict[str, Any]:
    return public_session(load_session(session_id))


@app.post("/api/sessions/{session_id}/generate")
async def api_generate_round(session_id: str, payload: SessionGenerateRequest) -> dict[str, Any]:
    try:
        session = await asyncio.to_thread(start_round_job, session_id, payload.parent_candidate_id)
        return public_session(session)
    except Exception as exc:
        with STATE_LOCK:
            try:
                session = load_session(session_id)
                session["status"] = "error"
                session["last_error"] = str(exc)
                session["updated_at"] = now_iso()
                save_session(session)
            except Exception:
                pass
        if isinstance(exc, HTTPException):
            raise exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/choose")
async def api_choose_candidate(session_id: str, payload: SessionChooseRequest) -> dict[str, Any]:
    with STATE_LOCK:
        session = load_session(session_id)
        latest = current_round(session)
        if not latest:
            raise HTTPException(status_code=400, detail="session has no generated round")
        candidate_ids = {candidate.get("id") for candidate in latest.get("candidates", [])}
        if payload.candidate_id not in candidate_ids:
            raise HTTPException(status_code=404, detail="candidate not found in current round")
        latest["selected_candidate_id"] = payload.candidate_id
        latest["selected_at"] = now_iso()
        session["status"] = "ready_to_generate"
        session["updated_at"] = now_iso()
        save_session(session)
    return public_session(session)


@app.get("/api/sessions/{session_id}/assets/{asset_name}")
async def api_session_asset(session_id: str, asset_name: str) -> FileResponse:
    root = session_asset_dir(session_id).resolve()
    file_path = (root / Path(asset_name).name).resolve()
    if not str(file_path).startswith(str(root)):
        raise HTTPException(status_code=403, detail="invalid asset path")
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="asset not found")
    media_type = "image/png" if file_path.suffix.lower() in IMAGE_EXTENSIONS else "application/json"
    return FileResponse(file_path, media_type=media_type, filename=file_path.name)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
