from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os, uuid, json, zipfile
from typing import List, Optional
import numpy as np  # for stereo stacking

from dsp import (
    load_audio_mono,
    save_wav,
    chroma_key_estimate,
    quality_pitch_shift,
    mix_signals,
    apply_effects,
    INTERVALS
)

app = FastAPI()
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

class VoicePart(BaseModel):
    interval: str
    gain: float = 1.0

class HarmonyConfig(BaseModel):
    key: Optional[str] = None
    mode: Optional[str] = None
    auto_key: bool = True
    parts: List[VoicePart]

@app.post("/harmonize")
async def harmonize(file: UploadFile = File(...), config: str = Form(...)):
    try:
        # Parse config JSON
        cfg = HarmonyConfig(**json.loads(config))

        # Save uploaded file temporarily
        temp_path = os.path.join(OUTPUT_DIR, f"temp_{uuid.uuid4().hex}.wav")
        with open(temp_path, "wb") as f:
            f.write(await file.read())

        # Load mono audio
        y, sr = load_audio_mono(temp_path)

        # Auto-detect key if requested
        if cfg.auto_key or not cfg.key:
            cfg.key, cfg.mode = chroma_key_estimate(y, sr)

        # Create harmony stems
        stems = [y]
        for part in cfg.parts:
            semis = INTERVALS.get(part.interval, 0)
            y_h = quality_pitch_shift(y, sr, semis) * float(part.gain)
            stems.append(y_h)

        # Mix all stems
        mix = mix_signals(stems)

        # Try applying effects, fall back to dry stereo if failed
        try:
            mix_stereo = apply_effects(mix, sr)  # returns stereo
        except Exception as fx_err:
            print("Effects failed, using dry stereo:", fx_err)
            mix_stereo = np.stack([mix, mix])  # (2, N)

        # Save mix
        mix_path = os.path.join(OUTPUT_DIR, "mix.wav")
        save_wav(mix_path, mix_stereo.T, sr)  # (N, 2)

        # Save stems and package into zip
        zip_name = os.path.join(OUTPUT_DIR, f"harmonies_{uuid.uuid4().hex}.zip")
        with zipfile.ZipFile(zip_name, "w") as z:
            z.write(mix_path, "mix.wav")
            for i, stem in enumerate(stems):
                stem_path = os.path.join(OUTPUT_DIR, f"stem_{i}.wav")
                save_wav(stem_path, stem, sr)
                z.write(stem_path, f"stems/stem_{i}.wav")

        # Force the browser to download instead of preview
        return FileResponse(
            zip_name,
            media_type="application/x-zip-compressed",
            filename=os.path.basename(zip_name),
            headers={"Content-Disposition": f'attachment; filename="{os.path.basename(zip_name)}"'}
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Harmonize failed: {e}")

@app.get("/intervals")
def intervals():
    return {"intervals": list(INTERVALS.keys())}
