import os
import json
import streamlit as st
from openai import OpenAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

# 1. الإعدادات العامة والتصميم الراقي
st.set_page_config(page_title="YU Smart Bot", page_icon="🎓", layout="wide")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;700&display=swap');
    * { font-family: 'Cairo', sans-serif; }
    .stApp { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: #f8fafc; }
    .stChatMessage { background: rgba(255, 255, 255, 0.05) !important; backdrop-filter: blur(10px); border-radius: 15px !important; border: 1px solid rgba(255, 255, 255, 0.1) !important; }
    .source-link { background: rgba(59, 130, 246, 0.2); padding: 5px 15px; border-radius: 20px; color: #60a5fa !important; text-decoration: none; border: 1px solid #3b82f6; }
    </style>
    """, unsafe_allow_html=True)

# 2. تحميل ملف الإعدادات والبيانات
@st.cache_data
def load_assets():
    with open("config.json", "r", encoding="utf-8") as f:
        conf = json.load(f)
    return conf

CONFIG = load_assets()
API_KEY = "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"
client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=API_KEY)

# 3. بناء محرك البحث الذكي (RAG)
@st.cache_resource
def build_knowledge_base():
    with open("yarmouk_data_pro.txt", "r", encoding="utf-8") as f:
        text = f.read()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    docs = splitter.create_documents([text])
    # استخدام موديل يدعم العربية بقوة
    embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
    return FAISS.from_documents(docs, embeddings)

vectorstore = build_knowledge_base()

# 4. الواجهة الجانبية والدردشة
with st.sidebar:
    st.image("https://www.yu.edu.jo/images/logo.png", width=150) # تأكد من رابط اللوجو
    st.title("لوحة التحكم")
    st.selectbox("تصفح الكليات", CONFIG["faculties"])
    st.info(f"نظام {CONFIG['university_name']} جاهز لخدمتك")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("اسأل عن التخصصات، الرسوم، أو القبول..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"): st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("⏳ جاري البحث في أرشيف اليرموك..."):
            # جلب المعلومات المتعلقة بالسؤال
            search_results = vectorstore.similarity_search(prompt, k=3)
            context = "\n".join([d.page_content for d in search_results])
            
            # محاولة جلب رابط المصدر من النص
            link = CONFIG["website"]
            if "===== PAGE:" in context:
                link = context.split("===== PAGE:")[1].split("=====")[0].strip()

            response = client.chat.completions.create(
                model="deepseek/deepseek-r1-0528:free",
                messages=[{"role": "system", "content": f"أنت مساعد جامعة اليرموك. أجب من هذا السياق فقط: {context}"}] + st.session_state.messages[-5:]
            )
            ans = response.choices[0].message.content
            if "<think>" in ans: ans = ans.split("</think>")[-1].strip()
            
            st.markdown(ans)
            st.markdown(f'<a href="{link}" target="_blank" class="source-link">🔗 الانتقال لمصدر المعلومة</a>', unsafe_allow_html=True)
            st.session_state.messages.append({"role": "assistant", "content": ans})