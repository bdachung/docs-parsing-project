from parsing import parse_pdf_structure

xml_tree = parse_pdf_structure("../data/Chip Huyen - Designing Machine Learning Systems_ An Iterative Process for Production-Ready Applications-O'Reilly Media (2022).pdf")

print(xml_tree)