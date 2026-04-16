import os

from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

try:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    
    if not api_key:
        raise ValueError("未读取到 .env 中的 DASHSCOPE_API_KEY")

    # --- 第一步：抓取网页数据 ---
    loader = WebBaseLoader(
        web_path="https://www.12371.cn/2020/06/01/ARTI1591021670041266.shtml#d1b"
        # bs_kwargs=dict(parse_only=bs4.SoupStrainer(id="UCAP-CONTENT"))
    )
    docs = loader.load()

    # 先切分网页正文，避免单段文本过长超出嵌入接口限制。
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    documents = text_splitter.split_documents(docs)

    # --- 第三步：配置通义千问 Embedding ---
    embeddings = DashScopeEmbeddings(
        model="text-embedding-v4",
        dashscope_api_key=api_key,
    )
    texts = [doc.page_content for doc in documents]
    metadatas = [doc.metadata for doc in documents]

    # 使用 from_texts 保持文本与来源的关联
    vector = FAISS.from_texts(texts, embeddings, metadatas=metadatas)

    # --- 第五步：测试检索 (可选) ---
    query = "这里面包含婚姻法吗"
    
    search_docs = vector.similarity_search(query)
    print(search_docs)


except Exception as e:
    print(f"错误信息：{e}")
    print("请参考文档：https://help.aliyun.com/model-studio/developer-reference/error-code")