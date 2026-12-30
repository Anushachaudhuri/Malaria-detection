"""Draw classroom figures from the audited manifest and measured predictions."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve, auc, confusion_matrix
from experiment import OUT, CLASSES, load_rgb, resize, augment, gradcam, keras

BLUE, RED = "#245f89", "#b94650"


def save(name):
    plt.tight_layout()
    plt.savefig(OUT / (name + ".png"), dpi=135, bbox_inches="tight")
    plt.close()


def pictures(name, items):
    fig, axes = plt.subplots(1, len(items), figsize=(3*len(items), 3), squeeze=False)
    for ax, (title, img) in zip(axes.flat, items):
        ax.imshow(img)
        ax.set_title(title)
        ax.axis("off")
    save(name)


def explore(df):
    counts = df.label.value_counts().sort_index()
    plt.figure(figsize=(5,3))
    plt.bar(CLASSES, counts, color=[BLUE,RED])
    plt.ylabel("Usable cells")
    save("classes")
    fig, ax = plt.subplots(figsize=(6,3))
    ax.hist([df.width, df.height], bins=30, label=["Width","Height"], color=[BLUE,RED])
    ax.set(xlabel="Pixels", ylabel="Cell images")
    ax.legend()
    save("dimensions")
    samples = df[df.split.eq("train")].groupby("label").sample(1, random_state=42)
    pictures("samples", [(CLASSES[r.label], load_rgb(r.path)) for r in samples.itertuples()])
    raw = load_rgb(samples.iloc[-1].path)
    scaled = resize(raw)/255.
    pictures("preprocessing", [(f"Original · {raw.shape[1]} × {raw.shape[0]}",raw),
                               ("Model input · 128 × 128",scaled)])
    layer = augment()
    pictures("augmentation", [("Original",scaled)] + [
        (f"Training view {i+1}",np.clip(layer(scaled[None],training=True)[0],0,1)) for i in range(3)])
    notes = [
        f"The cleaned set contains {counts[0]:,} uninfected and {counts[1]:,} parasitized cells.",
        "These labelled training examples show one crop from each class. Stain intensity alone is insufficient to assign a label.",
        f"Widths range from {df.width.min()} to {df.width.max()} pixels. Heights range from {df.height.min()} to {df.height.max()}.",
        "Resizing gives every crop the same shape. Scaling to [0, 1] preserves displayed colours.",
        "Random views change orientation, position and scale while retaining the original cell label."
    ]
    (OUT / "observations.txt").write_text("\n".join(notes), encoding="utf8")


def performance():
    test = pd.read_csv(OUT/"predictions.csv")
    stats = pd.read_csv(OUT/"comparison.csv").set_index("model")
    fig, axes = plt.subplots(2,2, figsize=(9,6))
    comments = []
    for row, name in enumerate(stats.index):
        h = pd.read_csv(OUT/f"{name}_history.csv")
        for ax, metric in zip(axes[row], ["accuracy","loss"]):
            for prefix, color in [("", BLUE), ("val_",RED)]:
                ax.plot(np.arange(len(h))+1,h[prefix+metric],label=prefix+metric,color=color)
            ax.set(title=f"{name.title()} · {metric}", xlabel="Epoch")
            ax.legend(fontsize=8)
        last = h.iloc[-1]
        gap = last.accuracy - last.val_accuracy
        if gap > .05 and last.val_loss > h.val_loss.min():
            verdict = "The final gap and rising validation loss suggest overfitting."
        elif max(last.accuracy, last.val_accuracy) < .65:
            verdict = "Both accuracies remain low on this balanced task, suggesting underfitting."
        else:
            verdict = "The final accuracies show no clear evidence of severe underfitting or overfitting by this simple check."
        comments.append(f"{name.title()} trained for {len(h)} epochs. Best validation loss occurred at epoch {h.val_loss.idxmin()+1}. Final train minus validation accuracy was {gap:+.1%}. {verdict}")
    save("learning")
    fig, axes = plt.subplots(1,2,figsize=(8,3))
    for ax,name in zip(axes,stats.index):
        cm = confusion_matrix(test.label,test[name]>=.5)
        sns.heatmap(cm,annot=True,fmt="d",cmap="Blues",cbar=False,ax=ax,
                    xticklabels=CLASSES,yticklabels=CLASSES)
        ax.set(title=name.title(),xlabel="Predicted",ylabel="Actual")
    save("confusion")
    for name in stats.index:
        fpr,tpr,_ = roc_curve(test.label,test[name])
        plt.plot(fpr,tpr,label=f"{name} · AUC {auc(fpr,tpr):.3f}")
    plt.plot([0,1],[0,1],"k--")
    plt.xlabel("False positive rate")
    plt.ylabel("Sensitivity")
    plt.legend()
    save("roc")
    correct = (test.optimized >= .5) == test.label
    for key,mask in [("correct",correct),("incorrect",~correct)]:
        subset = test[mask].groupby("label").head(2)
        if len(subset):
            pictures(key, [(f"True: {CLASSES[r.label]}\nPred: {CLASSES[int(r.optimized>=.5)]}",
                            load_rgb(r.path)) for r in subset.itertuples()])
    (OUT/"fit_notes.txt").write_text("\n".join(comments), encoding="utf8")
    example = test[test.label.eq(1)].iloc[0]
    img = resize(load_rgb(example.path))
    model = keras.models.load_model(OUT/"optimized.keras", compile=False)
    label = CLASSES[int(example.optimized >= .5)]
    pictures("gradcam", [("Input · Parasitized", img),
                         (f"Grad-CAM · {label}", gradcam(model, img))])
    base = (OUT.parent/"REPORT.md").read_text(encoding="utf8")
    manifest = pd.read_csv(OUT/"manifest.csv")
    splits = pd.crosstab(manifest.split, manifest.label).rename(columns=dict(enumerate(CLASSES)))
    splits["Patients"] = manifest.groupby("split").patient.nunique()
    splits["Cell share (%)"] = 100 * splits[CLASSES].sum(axis=1) / len(manifest)
    (OUT/"experimental_report.md").write_text(base+"\n\n## Patient split\n\n```text\n"+
        splits.round(2).to_string()+"\n```\n\n## Measured results\n\n"+
        "```text\n"+stats.round(4).to_string()+"\n```\n\n"+"\n\n".join(comments)+"\n\n"+
        (OUT/"observations.txt").read_text(encoding="utf8")+
        "\n\n" + "\n\n".join(f"![{name}]({name}.png)" for name in
            ["classes","samples","dimensions","preprocessing","augmentation",
             "learning","confusion","roc","correct","incorrect","gradcam"]
            if (OUT/f"{name}.png").exists()), encoding="utf8")


if __name__ == "__main__":
    explore(pd.read_csv(OUT/"manifest.csv"))
    performance()

