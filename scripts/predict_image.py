import argparse
from pathlib import Path
import torch
from PIL import Image, ImageDraw
from torchvision import transforms
from ultralytics import YOLO
from cnn_model import SeverityCNN

TF=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
def main():
 p=argparse.ArgumentParser(); p.add_argument('--image',required=True); p.add_argument('--yolo',default='models/road_defect_best.pt'); p.add_argument('--cnn',default='models/severity_cnn.pt'); p.add_argument('--output',default='results/integrated_result.jpg'); p.add_argument('--conf',type=float,default=0.25); args=p.parse_args()
 for f in (args.image,args.yolo,args.cnn):
  if not Path(f).exists(): raise SystemExit(f'File not found: {f}')
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); yolo=YOLO(args.yolo); ckpt=torch.load(args.cnn,map_location=device,weights_only=False); classes=ckpt.get('classes',['high','low']); cnn=SeverityCNN(len(classes)).to(device); cnn.load_state_dict(ckpt['state_dict']); cnn.eval()
 image=Image.open(args.image).convert('RGB'); draw=ImageDraw.Draw(image); result=yolo.predict(source=args.image,conf=args.conf,verbose=False)[0]; output=[]
 for box in result.boxes:
  xyxy=[int(v) for v in box.xyxy[0].tolist()]; x1,y1,x2,y2=xyxy; crop=image.crop((max(0,x1),max(0,y1),min(image.width,x2),min(image.height,y2)))
  if crop.width<4 or crop.height<4: continue
  with torch.no_grad():
   logits=cnn(TF(crop).unsqueeze(0).to(device)); probs=torch.softmax(logits,1)[0]; idx=int(probs.argmax().item()); severity=classes[idx]; severity_conf=float(probs[idx].item())
  cls_id=int(box.cls[0].item()); defect=result.names.get(cls_id,str(cls_id)); det_conf=float(box.conf[0].item()); label=f'{defect} {det_conf:.2f} | {severity.upper()} {severity_conf:.2f}'
  draw.rectangle((x1,y1,x2,y2),outline='red',width=3); draw.text((x1,max(0,y1-18)),label,fill='red'); output.append({'defect':defect,'detection_confidence':det_conf,'severity':severity,'severity_confidence':severity_conf,'bbox_xyxy':xyxy})
 out=Path(args.output); out.parent.mkdir(parents=True,exist_ok=True); image.save(out); print(f'Saved: {out.resolve()}'); print(output)
if __name__=='__main__': main()
