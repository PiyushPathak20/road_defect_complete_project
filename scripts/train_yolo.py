"""Optional YOLO26n training. Existing road_defect_best.pt can be reused instead."""
import argparse
from ultralytics import YOLO
import torch

def main():
 p=argparse.ArgumentParser(); p.add_argument('--data',required=True,help='Path to YOLO data.yaml'); p.add_argument('--epochs',type=int,default=50); p.add_argument('--imgsz',type=int,default=640); p.add_argument('--batch',type=int,default=8); p.add_argument('--name',default='road_defect_model'); args=p.parse_args()
 device=0 if torch.cuda.is_available() else 'cpu'
 print('PyTorch:',torch.__version__,'CUDA:',torch.cuda.is_available(),'Device:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
 model=YOLO('yolo26n.pt'); model.train(data=args.data,epochs=args.epochs,imgsz=args.imgsz,batch=args.batch,device=device,workers=2,project='runs/detect',name=args.name,pretrained=True,save=True)
 print('Training finished. Copy the generated weights/road_defect_best.pt to models/road_defect_best.pt if you want to use this newly trained model.')
if __name__=='__main__': main()
