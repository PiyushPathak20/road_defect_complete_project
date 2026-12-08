import argparse
from ultralytics import YOLO

def main():
 p=argparse.ArgumentParser(); p.add_argument('--weights',default='models/road_defect_best.pt');
 p.add_argument('--data',required=True); p.add_argument('--split',default='test',choices=['train','val','test']); args=p.parse_args()
 model=YOLO(args.weights); metrics=model.val(data=args.data,split=args.split)
 print('YOLO validation metrics:',metrics.results_dict)
 print('Do not describe confidence scores as model accuracy. Use the validation metrics above and explain dataset limitations.')
if __name__=='__main__': main()
