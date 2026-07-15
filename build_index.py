"""
离线索引构建脚本。

流程：
  PDF 解析（PyMuPDF/fitz，不依赖 cryptography，能处理加密PDF）
  → 递归字符分块（RecursiveCharacterTextSplitter）
  → 文本深度清洗
  → LangChain FAISS 向量索引（本地 bge-small-zh-v1.5）
  → BM25 关键词索引（jieba 分词）

运行方式：
    python build_index.py

注意：首次运行会自动下载 bge-small-zh-v1.5（约95MB），如连不上 HuggingFace：
    $env:HF_ENDPOINT = "https://hf-mirror.com"
    python build_index.py
"""
import re
from pathlib import Path
import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from config import PDF_SOURCE_DIR, INDEX_DIR, FAISS_INDEX_DIR, CHUNK_SIZE, CHUNK_OVERLAP
from lc_embeddings import LocalEmbeddings
import bm25_store

_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _sanitize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
    text = _CTRL.sub("", text)
    text = re.sub(r"[\ue000-\uf8ff]", "", text)
    return text


def load_pdfs() -> list[Document]:
    """
    用 PyMuPDF 读取所有PDF，按双栏排版逻辑重建文字顺序。
    PyMuPDF 不依赖 cryptography，对加密PDF会尝试无密码读取，
    读不到的页面会跳过但不会报错崩溃。
    """
    pdf_files = sorted(Path(PDF_SOURCE_DIR).glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"未找到 PDF 文件：{PDF_SOURCE_DIR}")

    print(f"Step 1/3  解析 {len(pdf_files)} 个 PDF...")
    all_docs = []

    for pdf_path in pdf_files:
        try:
            doc = fitz.open(pdf_path)
            for page_idx in range(len(doc)):
                page = doc[page_idx]
                # 双栏解析：按文本块坐标分左右栏
                blocks = page.get_text("blocks")
                if not blocks:
                    continue
                mid_x = page.rect.width / 2
                left, right = [], []
                for b in blocks:
                    x0, y0, x1, y1, text = b[0], b[1], b[2], b[3], b[4]
                    if not text.strip():
                        continue
                    if (x0 + x1) / 2 < mid_x:
                        left.append((y0, text))
                    else:
                        right.append((y0, text))
                left.sort(key=lambda t: t[0])
                right.sort(key=lambda t: t[0])
                full_text = "\n".join([t[1] for t in left] + [t[1] for t in right])
                clean = _sanitize(full_text)
                if len(clean) < 20:
                    continue
                all_docs.append(Document(
                    page_content=clean,
                    metadata={"source": pdf_path.name, "page": page_idx + 1},
                ))
            doc.close()
        except Exception as e:
            print(f"  [跳过] {pdf_path.name}: {e}")

    print(f"  共加载 {len(all_docs)} 页")
    return all_docs


def split_docs(all_docs: list[Document]) -> list[Document]:
    print("Step 2/3  分块 + 清洗...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    chunks = splitter.split_documents(all_docs)
    before = len(chunks)
    for c in chunks:
        if isinstance(c.page_content, str):
            c.page_content = _sanitize(c.page_content)
    chunks = [c for c in chunks if c.page_content.strip()]
    print(f"  分块完成：{before} → {len(chunks)} 个有效chunk")
    return chunks


def build():
    all_docs = load_pdfs()
    chunks = split_docs(all_docs)

    print("Step 3/3  构建向量索引（本地 Embedding，不消耗 API 额度）...")
    embeddings = LocalEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(str(FAISS_INDEX_DIR))
    print(f"  FAISS 索引已保存：{FAISS_INDEX_DIR}")

    print("         构建 BM25 关键词索引...")
    bm25_store.build_and_save([c.page_content for c in chunks])

    import pickle
    chunk_meta_path = FAISS_INDEX_DIR / "chunks_for_bm25.pkl"
    with open(chunk_meta_path, "wb") as f:
        pickle.dump(chunks, f)
    print(f"  chunk 元数据已保存：{chunk_meta_path}")
    print("\n索引构建完成，可以运行 main.py 开始问答。")


if __name__ == "__main__":
    build()