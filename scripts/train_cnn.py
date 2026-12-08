import argparse, csv, json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from cnn_model import SeverityCNN

def main():
    p=argparse.ArgumentParser(); p.add_argument('--data',default='data/cnn_severity'); p.add_argument('--epochs',type=int,default=15); p.add_argument('--batch-size',type=int,default=16); p.add_argument('--lr',type=float,default=1e-3); p.add_argument('--workers',type=int,default=0); args=p.parse_args()
    root=Path(args.data); train_dir=root/'train'; val_dir=root/'val'
    if not train_dir.exists(): raise SystemExit(f'Missing {train_dir}; run prepare_attain_crops.py first.')
    tf_train=transforms.Compose([transforms.Resize((224,224)),transforms.RandomHorizontalFlip(),transforms.RandomRotation(5),transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    tf_eval=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    train_ds=datasets.ImageFolder(train_dir,transform=tf_train)
    if len(train_ds.classes)<2: raise SystemExit(f'Need both Low and High classes in training data; found {train_ds.classes}')
    val_ds=datasets.ImageFolder(val_dir,transform=tf_eval) if val_dir.exists() and any(val_dir.iterdir()) else None
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_dl=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,num_workers=args.workers)
    val_dl=DataLoader(val_ds,batch_size=args.batch_size,shuffle=False,num_workers=args.workers) if val_ds else None

    model = SeverityCNN(num_classes=len(train_ds.classes)).to(device)

    # Calculate class weights to handle Low/High imbalance
    class_counts = torch.bincount(
        torch.tensor(train_ds.targets),
        minlength=len(train_ds.classes)
    ).float()

    if (class_counts == 0).any():
        raise SystemExit(f"Missing training examples for a class: {train_ds.classes}")

    class_weights = len(train_ds) / (
            len(train_ds.classes) * class_counts
    )
    class_weights = class_weights.to(device)

    print("Class order:", train_ds.classes)
    print("Training counts:", class_counts.tolist())
    print("Class weights:", class_weights.tolist())

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr
    )

    out=Path('models'); out.mkdir(exist_ok=True); history=[]; best=float('inf')
    print(f'Device={device}; classes={train_ds.classes}; train crops={len(train_ds)}; val crops={len(val_ds) if val_ds else 0}')
    for epoch in range(1,args.epochs+1):
        model.train(); total=correct=loss_sum=0
        for x,y in train_dl:
            x,y=x.to(device),y.to(device); optimizer.zero_grad(); logits=model(x); loss=criterion(logits,y); loss.backward(); optimizer.step()
            loss_sum+=loss.item()*y.size(0); correct+=(logits.argmax(1)==y).sum().item(); total+=y.size(0)
        train_loss=loss_sum/max(total,1); train_acc=correct/max(total,1)
        val_loss=None; val_acc=None
        if val_dl:
            model.eval(); vl=vc=vt=0
            with torch.no_grad():
                for x,y in val_dl:
                    x,y=x.to(device),y.to(device); logits=model(x); vl+=criterion(logits,y).item()*y.size(0); vc+=(logits.argmax(1)==y).sum().item(); vt+=y.size(0)
            val_loss=vl/max(vt,1); val_acc=vc/max(vt,1)
        monitored=val_loss if val_loss is not None else train_loss
        row={'epoch':epoch,'train_loss':train_loss,'train_accuracy':train_acc,'val_loss':val_loss,'val_accuracy':val_acc}; history.append(row)
        print(f"Epoch {epoch:02d}/{args.epochs} train_loss={train_loss:.4f} train_acc={train_acc:.4f}" + (f" val_loss={val_loss:.4f} val_acc={val_acc:.4f}" if val_loss is not None else ''))
        if monitored < best:
            best=monitored; torch.save({'state_dict':model.state_dict(),'classes':train_ds.classes,'num_classes':len(train_ds.classes)},out/'severity_cnn.pt')
    with open(out/'severity_classes.json','w',encoding='utf-8') as f: json.dump(train_ds.classes,f,indent=2)
    with open(out/'cnn_training_history.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=history[0].keys()); writer.writeheader(); writer.writerows(history)
    print('Saved models/severity_cnn.pt; run scripts/evaluate_cnn.py before reporting performance.')
if __name__=='__main__': main()
