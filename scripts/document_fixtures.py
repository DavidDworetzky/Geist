def document(kind, phrase="Find cobalt orchard"):
    import io
    import zipfile

    stream = io.BytesIO()
    if kind == "docx":
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr(
                "word/document.xml",
                f"""
                <w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
                  <w:body><w:p><w:r><w:t>caf\u00e9</w:t></w:r></w:p>
                  <w:tbl><w:tr><w:tc><w:p><w:r><w:t>{phrase}</w:t></w:r></w:p>
                  </w:tc></w:tr></w:tbl></w:body></w:document>""",
            )
    elif kind == "xlsx":
        from openpyxl import Workbook

        book = Workbook()
        book.active.append([phrase])
        book.save(stream)
    else:
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        for text in ["first page", phrase]:
            page = writer.add_blank_page(width=200, height=200)
            if kind == "scan":
                continue
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
                }
            )
            content = DecodedStreamObject()
            content.set_data(f"BT /F1 12 Tf 10 10 Td ({text}) Tj ET".encode())
            page[NameObject("/Contents")] = content
        if kind == "locked":
            writer.encrypt("fixture")
        writer.write(stream)
    return stream.getvalue()
