
import xml.etree.ElementTree as ET
from pathlib import Path

print("========== IAM XML INSPECTION ==========")

xml_folder = Path("dataset/xml")

print("XML folder exists:", xml_folder.exists())

xml_files = list(xml_folder.rglob("*.xml"))

print("Total XML files:", len(xml_files))

if len(xml_files) == 0:
    print("ERROR: No XML files found.")
else:
    xml_path = xml_files[0]

    print("\nSelected XML:", xml_path)

    tree = ET.parse(xml_path)
    root = tree.getroot()

    print("\nRoot tag:", root.tag)
    print("Root attributes:", root.attrib)

    print("\nFirst 30 XML elements:")

    for element in list(root.iter())[:30]:
        print(element.tag, element.attrib)

print("\n========== INSPECTION COMPLETE ==========")
