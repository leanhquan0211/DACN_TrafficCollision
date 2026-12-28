"""Render selected new B0 negative images for a score-blind visual eligibility check."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.storage_paths import output_path


def main():
    from PIL import Image,ImageDraw
    extra='--clean-pool' in sys.argv
    release='v003_e4_b0_clean_teacher_pool' if extra else 'v002_e4_b0_matched_images'
    d=json.loads((ROOT/'data/processed'/release/'images_manifest.json').read_text(encoding='utf-8'))
    images=sorted([x for x in d['images'] if not x['id'].startswith('base_')],key=lambda x:(x['video_id'],x['frame']))
    if extra:
        old=json.loads((ROOT/'outputs/system_evidence/v043_e4_b0_preparation/negative_visual_review/review_index.json').read_text(encoding='utf-8'))['images']
        reviewed={x['id'] for x in old};images=[x for x in images if x['id'] not in reviewed]
    out=output_path(ROOT,'system_evidence','v044_e4_b0_clean_teacher_preparation' if extra else 'v043_e4_b0_preparation',child='negative_visual_review');out.mkdir(exist_ok=False)
    pages=[]
    for start in range(0,len(images),48):
        canvas=Image.new('RGB',(1920,1664),'#161616');draw=ImageDraw.Draw(canvas)
        for j,item in enumerate(images[start:start+48]):
            im=Image.open(ROOT/item['image_path']).convert('RGB');im.thumbnail((320,180));x=j%6*320;y=j//6*208
            canvas.paste(im,(x,y+28));draw.text((x+4,y+3),item['video_id'][:32],fill='white');draw.text((x+4,y+15),'frame '+str(item['frame']),fill='white')
        page=out/f'normal_review_{start//48+1:02d}.jpg';canvas.save(page,quality=94);pages.append(page.name)
    with (out/'review_index.json').open('x',encoding='utf-8') as f:json.dump(dict(images=images,pages=pages,score_hidden=True),f,indent=2)
    print('NEW_NEGATIVE_IMAGES',len(images),'PAGES',len(pages))


if __name__=='__main__':main()
