import os
import soundfile as sf
import numpy as np
from kokoro import KPipeline

texto = os.environ.get("TEXTO") or "Sua empresa precisa de tecnologia? Desenvolvo sites, aplicativos e sistemas personalizados. Automatize seu atendimento pelo WhatsApp com inteligência artificial. Entre em contato e solicite seu orçamento."
voz = os.environ.get("VOZ") or "pm_alex"
pipeline = KPipeline(lang_code="p", repo_id="hexgrad/Kokoro-82M")
partes = []
for _, _, audio in pipeline(texto, voice=voz, speed=0.95):
    partes.extend([audio, np.zeros(4800, dtype=np.float32)])
sf.write("narracao.wav", np.concatenate(partes), 24000)
