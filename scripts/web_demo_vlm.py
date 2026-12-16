"""Streamlit UI for a local trained checkpoint."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
import torch
from PIL import Image
from eval_vlm import Chat, resolve_checkpoint


@st.cache_resource
def load_chat(path, modified):
    return Chat(path, device="cuda" if torch.cuda.is_available() else "cpu")


st.title("Jllama-Vision · 928M")
path = st.sidebar.text_input("本地权重路径（默认从 out 选择）")
thinking = st.sidebar.checkbox("开启思考模式")
ocr = st.sidebar.checkbox("优先高清切片")
uploads = st.file_uploader("上传图片，可多选", type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True)
images = [Image.open(f).convert("RGB") for f in uploads]
if images:
    st.image(images, width=200)
key = (path, tuple(f.file_id for f in uploads))
if st.sidebar.button("清空对话") or st.session_state.get("context") != key:
    st.session_state.context = key
    st.session_state.turns = []
turns = st.session_state.turns
for message in turns:
    st.chat_message(message["role"]).write(message["content"].replace("<image>", ""))
if question := st.chat_input("输入问题"):
    st.chat_message("user").write(question)
    prompt = ("<image>\n" * len(images) if not turns else "") + question
    try:
        weight = resolve_checkpoint(path)
        chat = load_chat(weight, weight.stat().st_mtime_ns)
        request = turns + [dict(role="user", content=prompt)]
        result = chat.answer(request, images, thinking=thinking, ocr=ocr)
        st.session_state.turns = request + [dict(role="assistant", content=result)]
        st.chat_message("assistant").write(result)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        st.error(str(exc))
