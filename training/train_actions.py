"""Experimental Qwen3-VL LoRA training on reviewed multi-image windows.

CUDA is required for this first training implementation. Validation-only is CPU safe.
"""
import argparse
import json
from pathlib import Path
from basket_engine.recognition import DEFAULT_MODEL, make_messages
from basket_engine.events import ACTIONS

def load_split(root, split):
    root=Path(root).resolve()
    rows=[json.loads(line) for line in (root/(split+".jsonl")).read_text(encoding="utf-8").splitlines() if line.strip()]
    for row in rows:
        images,times,ids=row["images"],row["timestamps_ms"],row["visible_ids"]
        if not images or not len(images)==len(times)==len(ids):
            raise ValueError("Sample has inconsistent image metadata")
        if times!=sorted(set(times)):
            raise ValueError("Frame timestamps must increase")
        for p in images:
            resolved=(root/p).resolve()
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise ValueError("Image missing or outside dataset")
        for e in row["answer"]["events"]:
            frame=e.get("frame")
            player=e.get("player_id")
            if e.get("action") not in ACTIONS or type(frame) is not int or not 0<=frame<len(times):
                raise ValueError("Invalid target event")
            if player is not None and (type(player) is not int or player not in ids[frame]):
                raise ValueError("Invalid target actor")
    return rows

def validate(root):
    splits={s:load_split(root,s) for s in ("train","valid","test")}
    if not splits["train"] or not splits["valid"]:
        raise ValueError("Training and validation both require reviewed samples")
    match_sets={s:{r["match_id"] for r in rows} for s,rows in splits.items()}
    for a,b in (("train","valid"),("train","test"),("valid","test")):
        if match_sets[a]&match_sets[b]:
            raise ValueError("A match appears across multiple splits")
    return splits

def train(args, splits):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model
    if not torch.cuda.is_available():
        raise RuntimeError("LoRA training currently requires CUDA; use --validate-only on your Mac")
    if Path(args.output).exists() and any(Path(args.output).iterdir()):
        raise ValueError("Use a new or empty model output directory")
    root=Path(args.dataset).resolve()
    processor=AutoProcessor.from_pretrained(args.model,size={"shortest_edge":4096,"longest_edge":args.max_pixels})
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model=Qwen3VLForConditionalGeneration.from_pretrained(
        args.model,dtype=dtype,attn_implementation="eager",low_cpu_mem_usage=True)
    model.config.use_cache=False
    targets=[name for name,module in model.named_modules()
             if isinstance(module,torch.nn.Linear)
             and not any(part in name.split(".") for part in ("visual","vision_tower","vision_model"))
             and name.rsplit(".",1)[-1] in ("q_proj","k_proj","v_proj","o_proj")]
    if not targets:
        raise RuntimeError("No compatible language attention layers found")
    model=get_peft_model(model,LoraConfig(r=args.rank,lora_alpha=2*args.rank,lora_dropout=.05,
                        target_modules=targets,task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def collate(examples):
        if len(examples)!=1:
            raise ValueError("Multi-image training uses batch size 1")
        row=examples[0]
        images=[]
        for path in row["images"]:
            with Image.open(root/path) as image:
                images.append(image.convert("RGB"))
        messages=make_messages(images,row["timestamps_ms"],row["visible_ids"])
        prefix=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        full=processor.apply_chat_template(messages+[{"role":"assistant","content":[
            {"type":"text","text":json.dumps(row["answer"],separators=(",",":"))}]}],
            tokenize=False,add_generation_prompt=False)
        inputs=processor(text=[full],images=images,return_tensors="pt")
        user=processor(text=[prefix],images=images,return_tensors="pt")
        n=user["input_ids"].shape[1]
        if n>=inputs["input_ids"].shape[1] or not torch.equal(user["input_ids"],inputs["input_ids"][:,:n]):
            raise ValueError("Chat-template prefix mismatch; cannot safely mask prompt")
        labels=inputs["input_ids"].clone()
        labels[:,:n]=-100
        labels[inputs["attention_mask"]==0]=-100
        inputs["labels"]=labels
        return dict(inputs)

    config=TrainingArguments(output_dir=args.output,per_device_train_batch_size=1,
        per_device_eval_batch_size=1,gradient_accumulation_steps=args.accumulation,
        num_train_epochs=args.epochs,max_steps=args.max_steps,learning_rate=args.lr,
        bf16=dtype==torch.bfloat16,fp16=dtype==torch.float16,
        gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False},
        remove_unused_columns=False,label_names=["labels"],prediction_loss_only=True,
        eval_strategy="epoch",save_strategy="epoch",save_total_limit=2,report_to=[],
        logging_steps=5,seed=42)
    trainer=Trainer(model=model,args=config,train_dataset=splits["train"],
                    eval_dataset=splits["valid"],data_collator=collate)
    trainer.train()
    adapter=Path(args.output)/"adapter"
    trainer.save_model(str(adapter))
    processor.save_pretrained(str(adapter))
    print("Adapter:",adapter)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--model",default=DEFAULT_MODEL)
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--max-steps",type=int,default=-1)
    p.add_argument("--rank",type=int,default=8)
    p.add_argument("--accumulation",type=int,default=8)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--max-pixels",type=int,default=256*32*32)
    p.add_argument("--validate-only",action="store_true")
    args=p.parse_args()
    if min(args.epochs,args.rank,args.accumulation,args.lr,args.max_pixels)<=0:
        p.error("Training parameters must be positive")
    splits=validate(args.dataset)
    print({k:len(v) for k,v in splits.items()})
    if not args.validate_only:
        train(args,splits)
