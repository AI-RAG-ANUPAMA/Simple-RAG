from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import JSONLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
import json
from langchain.schema import Document


def loadDocumentsWithLangChainModel(data_dir: str) -> List[Any]:
     # Use project root data folder
    dataFolderPath= Path(data_dir).resolve()
    print(f"[DEBUG] input files path: {dataFolderPath}")
    documents = []
    #For current project only we need to deal with jsonl file

    # JSONL files
    jsonlFiles = list(dataFolderPath.glob('**/*.jsonl'))
    print(f"[DEBUG] Found {len(jsonlFiles)} JSONL files: {[str(f) for f in jsonlFiles]}")
    for jsonlFile in jsonlFiles:
        print(f"[DEBUG] Loading JSONl: {jsonlFile}")
        with open(jsonlFile, "r", encoding="utf-8") as f:
         for line in f:
           try:
            data = json.loads(line)
            doc = Document(
                page_content=data.get("contents", ""),
                metadata={
                    "article_id": data.get("id"),
                    "url": data.get("url"),
                    "title": data.get("title"),
                    "article_type": data.get("article_type")
                }
            )
            documents.append(doc)
           except json.JSONDecodeError as e:
            print(f"Error decoding line: {e}")
           #print(f"[DEBUG] Json document with meta data  id {data.get('id')} created ")
    print(f"[DEBUG] Total Json documents  created from jsonlDocumnet {jsonlFile}: {len(documents)}")
    
    # for i, doc in enumerate(documents):
    #     print(f"Document {i+1}")
    #     print("Title:", doc.metadata.get("title"))
    #     # print("URL:", doc.metadata.get("url"))
    #     # print("Article Type:", doc.metadata.get("article_type"))
    #     # print("Content:", doc.page_content[:500], "...")  # Print first 500 characters
    #     # print("-" * 80)
    #print(documents)
    return documents # we get multiple json documents out of it

# Example usage
if __name__ == "__main__":
    docs = loadDocumentsWithLangChainModel("data")
    print(f"Loaded {len(docs)} documents.")
    #print("Example document:", docs[0] if docs else None)