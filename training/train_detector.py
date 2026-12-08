"""Fine-tune a RF-DETR detector on an explicitly prepared COCO dataset."""
import argparse
import json
from pathlib import Path

def validate_dataset(root):
    root=Path(root)
    expected={"player","basketball","hoop","referee"}
    categories=None
    for split in ("train","valid","test"):
        folder=root/split
        data=json.loads((folder/"_annotations.coco.json").read_text(encoding="utf-8"))
        mapping={c["id"]:c["name"] for c in data["categories"]}
        if not {"player","basketball","hoop"} <= set(mapping.values()) or not set(mapping.values()) <= expected:
            raise ValueError(f"{split}: categories must be player, basketball, hoop, optionally referee")
        if categories is None:
            categories=mapping
        elif mapping!=categories:
            raise ValueError(f"{split}: category IDs differ from train")
        images={i["id"]:i for i in data["images"]}
        if not images or not data["annotations"]:
            raise ValueError(f"{split}: empty images or annotations")
        for image in images.values():
            if not (folder/image["file_name"]).is_file():
                raise FileNotFoundError(folder/image["file_name"])
        for a in data["annotations"]:
            if a["image_id"] not in images or a["category_id"] not in mapping:
                raise ValueError(f"{split}: invalid annotation reference")
            if len(a["bbox"])!=4 or min(a["bbox"][2:])<=0:
                raise ValueError(f"{split}: invalid bounding box")
    return categories

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", choices=["nano","small"],default="nano")
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--grad-accum-steps",type=int,default=8)
    p.add_argument("--validate-only",action="store_true")
    a=p.parse_args()
    if min(a.epochs,a.batch_size,a.grad_accum_steps)<1:
        p.error("Training parameters must be positive")
    print("Categories:",validate_dataset(a.dataset))
    if a.validate_only:
        return
    from rfdetr import RFDETRNano, RFDETRSmall
    model={"nano":RFDETRNano,"small":RFDETRSmall}[a.model]()
    model.train(dataset_dir=a.dataset,epochs=a.epochs,batch_size=a.batch_size,
                grad_accum_steps=a.grad_accum_steps,output_dir=a.output)

if __name__=="__main__":
    main()
