"""Bundle the shared-test CSV tables into a dependency-free Excel workbook."""
import csv
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
REL = 'http://schemas.openxmlformats.org/package/2006/relationships'
DOCREL = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
ET.register_namespace('', NS)
ET.register_namespace('r', DOCREL)


def xml(element):
    return ET.tostring(element, encoding='utf-8', xml_declaration=True)


def column(index):
    result = ''
    while index:
        index, digit = divmod(index - 1, 26)
        result = chr(65 + digit) + result
    return result


def export():
    files = [('Common test pairs', 'common_test_pairs'), ('Input mappings', 'common_mappings'),
             ('Scores', 'matched_per_mapping_scores'), ('Mean SD', 'task_mean_sd'),
             ('Protocol audit', 'protocol_audit')]
    workbook = ET.Element(f'{{{NS}}}workbook')
    sheets = ET.SubElement(workbook, f'{{{NS}}}sheets')
    relationships = ET.Element('Relationships', xmlns=REL)
    content = ET.Element('Types', xmlns='http://schemas.openxmlformats.org/package/2006/content-types')
    ET.SubElement(content, 'Default', Extension='rels', ContentType='application/vnd.openxmlformats-package.relationships+xml')
    ET.SubElement(content, 'Default', Extension='xml', ContentType='application/xml')
    ET.SubElement(content, 'Override', PartName='/xl/workbook.xml', ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml')
    outer = ET.Element('Relationships', xmlns=REL)
    ET.SubElement(outer, 'Relationship', Id='rId1', Type=DOCREL + '/officeDocument', Target='xl/workbook.xml')
    output = ROOT / 'Common_test_benchmark_scores.xlsx'
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for number, (name, stem) in enumerate(files, 1):
            with (ROOT / 'source_data' / f'{stem}.csv').open() as handle:
                rows = list(csv.reader(handle))
            sheet = ET.Element(f'{{{NS}}}worksheet')
            views = ET.SubElement(sheet, f'{{{NS}}}sheetViews')
            view = ET.SubElement(views, f'{{{NS}}}sheetView', workbookViewId='0')
            ET.SubElement(view, f'{{{NS}}}pane', ySplit='1', topLeftCell='A2', activePane='bottomLeft', state='frozen')
            cols = ET.SubElement(sheet, f'{{{NS}}}cols')
            for i, head in enumerate(rows[0], 1):
                width = str(min(44, max(12, len(head) + 2)))
                ET.SubElement(cols, f'{{{NS}}}col', min=str(i), max=str(i), width=width, customWidth='1')
            data = ET.SubElement(sheet, f'{{{NS}}}sheetData')
            for row_number, values in enumerate(rows, 1):
                row = ET.SubElement(data, f'{{{NS}}}row', r=str(row_number))
                for i, value in enumerate(values, 1):
                    cell = ET.SubElement(row, f'{{{NS}}}c', r=f'{column(i)}{row_number}')
                    try:
                        float(value)
                    except ValueError:
                        cell.set('t', 'inlineStr')
                        ET.SubElement(ET.SubElement(cell, f'{{{NS}}}is'), f'{{{NS}}}t').text = value
                    else:
                        ET.SubElement(cell, f'{{{NS}}}v').text = value
            ET.SubElement(sheet, f'{{{NS}}}autoFilter', ref=f'A1:{column(len(rows[0]))}{len(rows)}')
            archive.writestr(f'xl/worksheets/sheet{number}.xml', xml(sheet))
            ET.SubElement(sheets, f'{{{NS}}}sheet', name=name, sheetId=str(number), attrib={f'{{{DOCREL}}}id': f'rId{number}'})
            ET.SubElement(relationships, 'Relationship', Id=f'rId{number}', Type=DOCREL + '/worksheet', Target=f'worksheets/sheet{number}.xml')
            ET.SubElement(content, 'Override', PartName=f'/xl/worksheets/sheet{number}.xml', ContentType='application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml')
        archive.writestr('xl/workbook.xml', xml(workbook))
        archive.writestr('xl/_rels/workbook.xml.rels', xml(relationships))
        archive.writestr('_rels/.rels', xml(outer))
        archive.writestr('[Content_Types].xml', xml(content))
    with ZipFile(output) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            ET.fromstring(archive.read(name))
        for number, (_, stem) in enumerate(files, 1):
            tree = ET.fromstring(archive.read(f'xl/worksheets/sheet{number}.xml'))
            restored = []
            for row in tree.findall(f'.//{{{NS}}}sheetData/{{{NS}}}row'):
                restored.append([''.join(cell.itertext()) for cell in row])
            with (ROOT / 'source_data' / f'{stem}.csv').open() as handle:
                assert restored == list(csv.reader(handle))
    print(output)


if __name__ == '__main__':
    export()
