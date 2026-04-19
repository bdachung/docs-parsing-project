from parsing import parse_pdf_structure

xml_tree = parse_pdf_structure("../data/Chip Huyen - Designing Machine Learning Systems_ An Iterative Process for Production-Ready Applications-O'Reilly Media (2022) - 3 first sections.pdf")

print(xml_tree)