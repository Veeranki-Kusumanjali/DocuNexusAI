import json
from pathlib import Path
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.chunking import HybridChunker

options = PdfPipelineOptions()
options.do_ocr = False
converter = DocumentConverter(
    format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
chunker = HybridChunker()
records = []

for pdf in Path("data").glob("*.pdf"):
    try:
        doc = converter.convert(pdf).document
        for chunk in chunker.chunk(dl_doc=doc):
            records.append({"source": pdf.name,
                            "text": chunker.contextualize(chunk=chunk)})
        print("Done:", pdf.name)
    except Exception as e:
        print("Failed:", pdf.name, str(e)[:300])

with open("chunks.json", "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2, ensure_ascii=False)

print("Total chunks:", len(records))
