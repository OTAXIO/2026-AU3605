"""Reconstruct experimental inputs only from course-supplied materials.

This script never extracts a published segmentation as an experimental input.
Published result panels are retained separately for qualitative comparison.
"""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
from PIL import Image
from pypdf import PdfReader

CODE = Path(__file__).resolve().parent


def find_materials():
    # The paper PDF and the course image ZIP are looked up one or two levels
    # above the code directory; the first directory holding a ZIP is used.
    for d in (CODE.parent, CODE.parent.parent):
        if any(d.glob('*.zip')):
            return d
    return CODE.parent.parent


ASSIGNMENT = find_materials()

PAPER_CROPS = {
    'girl': (5, 0, (0, 0, 282, 282)),
    'baboon': (5, 0, (298, 0, 581, 282)),
    'goldhill': (5, 0, (597, 0, 945, 282)),
    'characters': (6, 1, (0, 0, 365, 355)),
    'nerve': (6, 1, (380, 0, 681, 355)),
    'tissue': (6, 1, (696, 0, 945, 355)),
    'leg': (9, 1, (0, 0, 315, 320)),
    'head': (10, 1, (0, 0, 315, 327)),
}
# PDF page 13, Fig. 24: four panels on one embedded raster. The same
# interior margin removes separators and printed panel letters.
NOISE_BOXES = [(x+2, 2, x+222, 226) for x in (0, 240, 480, 720)]
NATIVE_NAMES = {
    '1_gray.bmp': 'girl', '13.bmp': 'baboon', '14.bmp': 'fingerprint',
    '22.bmp': 'head', '23.bmp': 'leg',
    '6.jpg': 'handwriting', '8_gray.bmp': 'rice',
}
# Canvas file 14103189 uses numbered filenames. Normalize to the same
# local filenames as the course copy; membership, not naming, sets coverage.
CANVAS_NAMES = {
    '1.bmp':'1_gray.bmp', '2.jpg':'6.jpg', '3.bmp':'8_gray.bmp',
    '4.bmp':'13.bmp', '5.bmp':'14.bmp', '6.bmp':'22.bmp', '7.bmp':'23.bmp',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare():
    (CODE/'inputs'/'paper').mkdir(parents=True, exist_ok=True)
    (CODE/'references').mkdir(exist_ok=True)
    (CODE/'evidence').mkdir(exist_ok=True)
    pdf = next(ASSIGNMENT.glob('*.pdf'), None)
    if pdf is None:
        pdf = CODE/'references'/'Wang_Bai_2003.pdf'
    else:
        shutil.copyfile(pdf, CODE/'references'/'Wang_Bai_2003.pdf')
    archive = next(ASSIGNMENT.glob('*.zip'), None)
    archive_names = {}
    if archive:
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                original = Path(item.filename).name
                name = CANVAS_NAMES.get(original,original)
                if not item.is_dir() and name in NATIVE_NAMES:
                    if name in archive_names:
                        raise ValueError(f'Duplicate input in image archive: {name}')
                    (CODE/'inputs'/name).write_bytes(z.read(item))
                    archive_names[name] = original
        missing = set(CANVAS_NAMES.values()) - archive_names.keys()
        if missing:
            raise ValueError(f'Missing required course image files: {sorted(missing)}')
    reader = PdfReader(pdf)
    noise = CODE/'inputs'/'paper_noise'
    noise.mkdir(exist_ok=True)
    fig24 = reader.pages[12].images[0].image.convert('L')
    noise_manifest = []
    for label, box in zip('abcd', NOISE_BOXES):
        target = noise/(label+'.png')
        fig24.crop(box).save(target)
        noise_manifest.append(dict(panel=label, page=13, figure=24, image_index=0,
                                   crop_box=box, source_pdf_sha256=sha256(pdf),
                                   file=target.relative_to(CODE).as_posix(), sha256=sha256(target)))
    (CODE/'evidence'/'paper_noise_manifest.json').write_text(
        json.dumps(noise_manifest, indent=2), encoding='utf8')
    manifest = []
    for name, (page, index, box) in PAPER_CROPS.items():
        image = reader.pages[page].images[index].image.convert('L').crop(box)
        target = CODE/'inputs'/'paper'/(name+'.png')
        image.save(target)
        manifest.append(dict(id='paper_'+name, name=name, source='PDF embedded figure',
                             file=target.relative_to(CODE).as_posix(), page=page+1,
                             image_index=index, crop_box=list(box), size=list(image.size),
                             sha256=sha256(target), source_pdf_sha256=sha256(pdf),
                             grayscale='Already grayscale; no resizing.'))
    for file, name in NATIVE_NAMES.items():
        target = CODE/'inputs'/file
        image = Image.open(target)
        manifest.append(dict(id='native_'+name, name=name,
                             source='Course image archive',
                             canvas_filename=next((k for k,v in CANVAS_NAMES.items() if v==file),None),
                             file=target.relative_to(CODE).as_posix(), size=list(image.size),
                             sha256=sha256(target), mode=image.mode,
                             grayscale='Pillow RGB to L: round(0.299R+0.587G+0.114B). No resizing.'))
    # Original published binary result panels: read-only visual evidence.
    results = CODE/'references'/'published_results'
    results.mkdir(exist_ok=True)
    for name, page, index in [('girl', 7, 0), ('baboon', 7, 1), ('goldhill', 7, 2),
                              ('characters', 8, 0), ('nerve', 8, 1), ('tissue', 8, 2),
                              ('leg', 10, 3), ('head', 10, 0)]:
        reader.pages[page].images[index].image.save(results/(name+'.png'))
    source_text = ASSIGNMENT/'课程大作业.txt'
    if source_text.exists():
        shutil.copyfile(source_text, CODE/'references'/'assignment.txt')
    (CODE/'evidence'/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
    print(f'Prepared {len(manifest)} inputs. Original materials unchanged.')
    return manifest


if __name__ == '__main__':
    prepare()
