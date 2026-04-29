import logging
from pathlib import Path
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import settings

logger = logging.getLogger(__name__)

def load_pdfs(data_dir: str = "data") -> list:
    """Load all PDFs from data directory and return raw documents."""
    data_path = Path(data_dir)
    pdf_files = list(data_path.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {data_dir}/")

    all_docs = []
    for pdf_path in pdf_files:
        logger.info(f"Loading: {pdf_path.name}")
        loader = PyMuPDFLoader(str(pdf_path))
        docs = loader.load()
        logger.info(f"  -> {len(docs)} pages loaded")
        all_docs.extend(docs)

    logger.info(f"Total pages loaded: {len(all_docs)}")
    return all_docs


def split_documents(docs: list) -> list:
    """Split documents into chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info(f"Total chunks created: {len(chunks)}")
    return chunks


def load_and_split(data_dir: str = "data") -> list:
    """Main entry point: load PDFs and return chunks."""
    docs = load_pdfs(data_dir)
    chunks = split_documents(docs)
    return chunks
