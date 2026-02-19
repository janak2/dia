from dia.model import Dia
from pathlib import Path
import re
import torch

model = Dia.from_pretrained("nari-labs/Dia-1.6B-0626", compute_dtype="float16")

clone_from_text = "[S1] Dia is an open weights text to dialogue model. [S2] You get full control over scripts and voices. [S1] Wow. Amazing. (laughs) [S2] Try it now on Git hub or Hugging Face."

root_dir = Path(__file__).parent.parent
clone_from_audio = str(root_dir / "simple.mp3")

text_to_generate = "[S1] Hello, how are you? [S2] I'm good, thank you."

traces_dir = root_dir / "traces"
traces_dir.mkdir(exist_ok=True)

with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=False,
    profile_memory=False,
    with_stack=True,
) as prof:
    output = model.generate(
        clone_from_text + text_to_generate,
        audio_prompt=clone_from_audio,
        use_torch_compile=False,
        verbose=True,
        cfg_scale=4.0,
        temperature=1.8,
        top_p=0.90,
        cfg_filter_top_k=50,
    )

trace_path = str(traces_dir / "voice_clone_trace_2.json")
prof.export_chrome_trace(trace_path)

with open(trace_path, "rb") as f:
    data = f.read()
text = data.decode("utf-8", errors="replace")
text = re.sub(r"[\x00-\x09\x0b-\x1f]", "", text)


def escape_inner_quotes(m):
    prefix, value, suffix = m.group(1), m.group(2), m.group(3)
    value = value.replace("\\", "\\\\").replace('"', '\\"')
    return f"{prefix}{value}{suffix}"


text = re.sub(
    r'("name": ")(.*?)(", "pid")',
    escape_inner_quotes,
    text,
)
with open(trace_path, "w", encoding="utf-8") as f:
    f.write(text)

model.save_audio("voice_clone.mp3", output)
