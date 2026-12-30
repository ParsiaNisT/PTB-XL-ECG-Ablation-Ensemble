"""PTB-XL final native-signal evaluation.
Original M09, M10, M11 and ablation architecture definitions extracted
from the actual research notebook. No fitting and no threshold tuning.
Run from the existing Colab runtime with Google Drive mounted.
"""
from pathlib import Path
import ast, hashlib, json, random, shutil, sys, tempfile, zipfile, subprocess
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from tqdm.auto import tqdm


class InceptionModule(nn.Module):

    def __init__(self, in_channels, filters=32):
        super().__init__()

        bottleneck_channels = 32

        self.bottleneck = nn.Conv1d(
            in_channels,
            bottleneck_channels,
            kernel_size=1,
            bias=False
        )

        self.branches = nn.ModuleList([
            nn.Conv1d(
                bottleneck_channels,
                filters,
                kernel_size=k,
                padding=k // 2,
                bias=False
            )
            for k in [9, 19, 39]
        ])

        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(
                kernel_size=3,
                stride=1,
                padding=1
            ),
            nn.Conv1d(
                in_channels,
                filters,
                kernel_size=1,
                bias=False
            )
        )

        self.bn = nn.BatchNorm1d(filters * 4)
        self.relu = nn.ReLU()

    def forward(self, x):

        z = self.bottleneck(x)

        outputs = [
            branch(z)
            for branch in self.branches
        ]

        outputs.append(self.pool_branch(x))

        z = torch.cat(outputs, dim=1)

        return self.relu(self.bn(z))

class InceptionResidualBlock(nn.Module):

    def __init__(self, in_channels, filters=32):
        super().__init__()

        out_channels = filters * 4

        self.layers = nn.Sequential(
            InceptionModule(in_channels, filters),
            InceptionModule(out_channels, filters),
            InceptionModule(out_channels, filters)
        )

        self.shortcut = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm1d(out_channels)
        )

        self.relu = nn.ReLU()

    def forward(self, x):

        return self.relu(
            self.layers(x) + self.shortcut(x)
        )

class InceptionTimeECG(nn.Module):

    def __init__(self, num_classes=5):
        super().__init__()

        self.encoder = nn.Sequential(
            InceptionResidualBlock(12, 32),
            InceptionResidualBlock(128, 32)
        )

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.classifier = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.encoder(x)
        x = self.pool(x).squeeze(-1)

        return self.classifier(x)

class ECGConvBlock10(nn.Module):

    def __init__(self, cin, cout, kernel):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv1d(
                cin, cout, kernel,
                padding=kernel // 2,
                bias=False
            ),
            nn.BatchNorm1d(cout),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.10)
        )

    def forward(self, x):
        return self.block(x)

class TemporalAttention10(nn.Module):

    def __init__(self, dim):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x):

        scores = self.attention(x)

        weights = torch.softmax(
            scores, dim=1
        )

        context = torch.sum(
            weights * x, dim=1
        )

        return context

class ECGBiLSTMAttention10(nn.Module):

    def __init__(self, num_classes=5):
        super().__init__()

        self.encoder = nn.Sequential(
            ECGConvBlock10(12, 64, 15),
            ECGConvBlock10(64, 128, 9),
            ECGConvBlock10(128, 192, 7),
            ECGConvBlock10(192, 256, 5)
        )

        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.25
        )

        self.norm = nn.LayerNorm(256)

        self.attention = TemporalAttention10(256)

        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.35),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.encoder(x)

        x = x.transpose(1, 2)

        x, _ = self.lstm(x)

        x = self.norm(x)

        context = self.attention(x)

        maximum = x.max(dim=1).values

        features = torch.cat(
            [context, maximum],
            dim=1
        )

        return self.classifier(features)

class Inception11(nn.Module):

    def __init__(self, cin, filters=32):
        super().__init__()

        self.bottleneck = nn.Conv1d(
            cin, 32, 1, bias=False
        )

        self.branches = nn.ModuleList([
            nn.Conv1d(
                32, filters,
                kernel_size=k,
                padding=k // 2,
                bias=False
            )
            for k in [9, 19, 39]
        ])

        self.pool_branch = nn.Sequential(
            nn.MaxPool1d(3, stride=1, padding=1),
            nn.Conv1d(cin, filters, 1, bias=False)
        )

        self.norm = nn.BatchNorm1d(filters * 4)
        self.activation = nn.GELU()

    def forward(self, x):

        z = self.bottleneck(x)

        outputs = [
            branch(z)
            for branch in self.branches
        ]

        outputs.append(self.pool_branch(x))

        z = torch.cat(outputs, dim=1)

        return self.activation(self.norm(z))

class ChannelAttention11(nn.Module):

    def __init__(self, channels, reduction=8):
        super().__init__()

        hidden = max(channels // reduction, 8)

        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels)
        )

    def forward(self, x):

        avg = x.mean(dim=-1)
        maximum = x.amax(dim=-1)

        weights = torch.sigmoid(
            self.mlp(avg) + self.mlp(maximum)
        )

        return x * weights.unsqueeze(-1)

class ResidualAttention11(nn.Module):

    def __init__(self, cin, filters=32):
        super().__init__()

        cout = filters * 4

        self.encoder = nn.Sequential(
            Inception11(cin, filters),
            Inception11(cout, filters),
            Inception11(cout, filters)
        )

        self.attention = ChannelAttention11(cout)

        self.shortcut = nn.Sequential(
            nn.Conv1d(cin, cout, 1, bias=False),
            nn.BatchNorm1d(cout)
        )

        self.activation = nn.GELU()
        self.dropout = nn.Dropout1d(0.10)

    def forward(self, x):

        z = self.encoder(x)
        z = self.attention(z)
        z = self.dropout(z)

        return self.activation(
            z + self.shortcut(x)
        )

class ClassAttention11(nn.Module):

    def __init__(self, channels, classes=5):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Conv1d(channels, 64, 1),
            nn.Tanh(),
            nn.Conv1d(64, classes, 1)
        )

    def forward(self, x):

        scores = self.attention(x)

        weights = torch.softmax(scores, dim=-1)

        context = torch.einsum(
            "bkt,bct->bkc",
            weights,
            x
        )

        return context, weights

class MSRAInception11(nn.Module):

    def __init__(self, num_classes=5):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv1d(12, 64, 15, padding=7,
                      bias=False),
            nn.BatchNorm1d(64),
            nn.GELU()
        )

        self.encoder = nn.Sequential(
            ResidualAttention11(64, 32),
            nn.AvgPool1d(2),
            ResidualAttention11(128, 32)
        )

        self.class_attention = ClassAttention11(
            128, num_classes
        )

        self.classifiers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(384, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(64, 1)
            )
            for _ in range(num_classes)
        ])

    def forward(self, x, return_attention=False):

        x = self.stem(x)
        x = self.encoder(x)

        context, weights = self.class_attention(x)

        avg = x.mean(dim=-1)
        maximum = x.amax(dim=-1)

        outputs = []

        for i, classifier in enumerate(
            self.classifiers
        ):

            features = torch.cat([
                context[:, i],
                avg,
                maximum
            ], dim=1)

            outputs.append(classifier(features))

        logits = torch.cat(outputs, dim=1)

        if return_attention:
            return logits, weights

        return logits

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class UniformClassAttention(nn.Module):

    def __init__(self, num_classes=5):
        super().__init__()
        self.num_classes = num_classes

    def forward(self, x):

        B, C, T = x.shape

        weights = x.new_full(
            (B, self.num_classes, T),
            1.0 / T
        )

        context = x.mean(dim=-1)

        context = context.unsqueeze(1).expand(
            -1, self.num_classes, -1
        )

        return context, weights

class ZeroShortcut(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):

        return x.new_zeros(
            x.size(0),
            self.channels,
            x.size(2)
        )

def build_ablation(variant, seed=42):

    set_seed(seed)

    model = MSRAInception11(num_classes=5)

    for block in list(model.modules()):

        # Remove channel attention

        if variant in ["A01", "A05"]:

            if isinstance(block, ResidualAttention11):

                block.attention = nn.Identity()

        # Remove residual shortcuts

        if variant == "A03":

            if isinstance(block, ResidualAttention11):

                channels = block.shortcut[0].out_channels

                block.shortcut = ZeroShortcut(channels)

        # Parameter-matched single-scale kernels

        if variant == "A04":

            if isinstance(block, Inception11):

                old = block.branches[0]

                block.branches = nn.ModuleList([

                    nn.Conv1d(
                        old.in_channels,
                        old.out_channels,
                        kernel_size=23,
                        padding=11,
                        bias=False
                    )

                    for _ in range(3)
                ])

    # Remove learned temporal attention

    if variant in ["A02", "A05"]:

        model.class_attention = UniformClassAttention(
            num_classes=5
        )

    return model


BASE = Path("/content/drive/MyDrive/ECG_Research")
CACHE = BASE / "Processed"
OUT = BASE / "Final_Evaluation"
OUT.mkdir(parents=True, exist_ok=True)
PRED = OUT / "Native_Test_Predictions"
PRED.mkdir(exist_ok=True)
assert torch.cuda.is_available(), "T4 GPU is not connected."
device = torch.device("cuda")
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

classes = np.load(CACHE / "classes.npy").tolist()
assert classes == ["NORM", "MI", "STTC", "CD", "HYP"]
metadata = pd.read_csv(CACHE / "metadata.csv")
manifest = pd.read_csv(OUT / "test_record_manifest.csv")
assert metadata.ecg_id.is_unique
assert len(metadata) == 21388
masks = {"train":metadata.strat_fold <= 8,
         "val":metadata.strat_fold == 9,
         "test":metadata.strat_fold == 10}
split_metadata = {k:metadata.loc[v].reset_index(drop=True) for k,v in masks.items()}
for col in ["ecg_id","patient_id","strat_fold"]:
    np.testing.assert_array_equal(manifest[col],split_metadata["test"][col])
pilot = pd.read_csv(BASE/"Pilot"/"ptbxl_database.csv")
exposed = manifest.patient_id.isin(set(pilot.patient_id)).to_numpy()
assert np.array_equal(exposed,manifest.pilot_exposed.to_numpy())
assert len(exposed)==2158 and exposed.sum()==113
clean = ~exposed
assert clean.sum()==2045 and manifest.loc[clean,"patient_id"].nunique()==1789
Y = {k:np.load(CACHE/f"y_{k}.npy") for k in masks}
X = {k:np.load(CACHE/f"X_{k}.npy",mmap_mode="r") for k in masks}
for k,n in [("train",17084),("val",2146),("test",2158)]:
    assert X[k].shape==(n,12,1000)
    assert Y[k].shape==(n,5)
    assert np.isin(Y[k],[0,1]).all()
    assert len(split_metadata[k])==n
mean = np.load(CACHE/"mean.npy").reshape(12,1).astype(np.float32)
std = np.load(CACHE/"std.npy").reshape(12,1).astype(np.float32)
assert np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all()

# Rebuild labels and verify every record's order against original metadata.
# Use local archive to avoid thousands of random reads through Google Drive.
print("\n===== RAW WAVEFORM AND LABEL AUDIT =====",flush=True)
try:
    import wfdb
except ImportError:
    print("Installing WFDB for original waveform audit...",flush=True)
    subprocess.check_call([sys.executable,"-m","pip","install","-q","wfdb"])
    import wfdb

rng=np.random.default_rng(42)
with tempfile.TemporaryDirectory(prefix="ecg_final_",dir="/content") as td:
    tmp=Path(td)
    archive=tmp/"PTBXL_FULL.zip"
    print("Copying archived PTB-XL locally for waveform verification...",flush=True)
    shutil.copyfile(BASE/"PTBXL_FULL.zip",archive)
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        def find_member(suffix):
            suffix=suffix.replace("\\","/")
            hits=[n for n in names if n==suffix or n.endswith("/"+suffix)]
            if len(hits)!=1:
                raise RuntimeError(f"Expected one archive entry for {suffix}; found {len(hits)}")
            return hits[0]
        with z.open(find_member("ptbxl_database.csv")) as f:
            raw=pd.read_csv(f)
        with z.open(find_member("scp_statements.csv")) as f:
            scp=pd.read_csv(f,index_col=0)
        mapping=scp.loc[scp["diagnostic"]==1,"diagnostic_class"].to_dict()
        expected=[]
        for codes in raw.scp_codes:
            active={mapping[c] for c in ast.literal_eval(codes) if c in mapping}
            expected.append([int(c in active) for c in classes])
        expected=np.asarray(expected,dtype=np.float32)
        enabled=expected.sum(1)>0
        raw=raw.loc[enabled].reset_index(drop=True)
        expected=expected[enabled]
        for c in ["ecg_id","patient_id","filename_lr","strat_fold"]:
            np.testing.assert_array_equal(raw[c],metadata[c])
        for k,m in masks.items():
            np.testing.assert_array_equal(Y[k],expected[m.to_numpy()])
        # Build exact archive lookup once. In original data each filename_lr is unique.
        possible={}
        for n in names:
            if n.endswith((".hea",".dat")):
                possible.setdefault(Path(n).name,[]).append(n)
        def extract_record(stem):
            record=tmp/"record"
            record.mkdir(exist_ok=True)
            basename=Path(stem).name
            for ext in [".hea",".dat"]:
                suffix=stem+ext
                hits=[n for n in possible.get(basename+ext,[]) if n==suffix or n.endswith("/"+suffix)]
                if len(hits)!=1:
                    raise RuntimeError(f"Missing/ambiguous record {suffix}")
                (record/(basename+ext)).write_bytes(z.read(hits[0]))
            return record/basename
        # Audit all 2158 test waveforms; random 12 train and 12 validation waveforms.
        counts={}
        max_errors={}
        for k in ["train","val","test"]:
            indices=np.arange(len(X[k])) if k=="test" else np.sort(rng.choice(len(X[k]),12,replace=False))
            max_err=0.0
            for i in tqdm(indices,desc=f"Raw waveform audit: {k}"):
                row=split_metadata[k].iloc[i]
                local=extract_record(str(row.filename_lr))
                signal,info=wfdb.rdsamp(str(local))
                assert signal.shape==(1000,12) and info["fs"]==100
                signal=signal.T.astype(np.float32)
                signal-=mean
                signal/=std
                original=np.asarray(X[k][i])
                if not np.allclose(original,signal,atol=1e-5,rtol=1e-5):
                    raise AssertionError(f"Waveform mismatch {k}, ecg_id={row.ecg_id}")
                max_err=max(max_err,float(np.abs(original-signal).max()))
                for ext in [".hea",".dat"]:
                    local.with_suffix(ext).unlink()
            counts[k]=len(indices)
            max_errors[k]=max_err
            print(f"{k}: {counts[k]} raw signals verified; max abs error={max_err:.8g}",flush=True)
print("RAW SIGNAL AND LABEL AUDIT: PASS",flush=True)
(OUT/"waveform_audit.json").write_text(json.dumps({"records_checked":counts,"max_abs_error":max_errors,"atol":1e-5,"rtol":1e-5,"seed":42,"note":"All test records; 12 sampled train and validation records. Saved normalization parameters applied to raw signals."},indent=2))

# Define the complete model set, before inspecting any test scores.
params={"A00":636202,"A01":627722,"A02":627621,"A03":611114,"A04":648490,"A05":619141}
specs=[]
for seed in [42,123,2026]:
    root=BASE/"Architecture_Ablation_Study" if seed==42 else BASE/"MultiSeed_Architecture_Study"/f"Seed_{seed}"
    for mid in sorted(params):
        folder=root/mid
        specs.append(dict(name=f"{mid}_seed{seed}",model=mid,seed=seed,
                          params=params[mid],path=folder/"best_model.pth",
                          vpath=folder/"best_val_predictions.npy",tpath=folder/"val_targets.npy"))
ensemble_dir=BASE/"Full_M12_Ensemble"
for mid,folder,count in [
    ("M09","Full_M09_Inception_Seed42",473989),
    ("M10","Full_M10_BiLSTM_Attention_Seed42",1394950),
    ("M11","Full_M11_Hybrid_Seed42",636202)]:
    specs.append(dict(name=mid,model=mid,seed=42,params=count,path=BASE/folder/"best_model.pth",
                      vpath=ensemble_dir/f"{mid}_val_predictions.npy",tpath=ensemble_dir/"val_targets.npy"))

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def load_model(spec):
    mid=spec["model"]
    if mid.startswith("A"):
        net=build_ablation(mid,seed=spec["seed"])
    elif mid=="M09": net=InceptionTimeECG()
    elif mid=="M10": net=ECGBiLSTMAttention10()
    else: net=MSRAInception11()
    assert sum(p.numel() for p in net.parameters())==spec["params"],spec["name"]
    state=torch.load(spec["path"],map_location="cpu",weights_only=True)
    net.load_state_dict(state,strict=True)
    return net.to(device).eval()

# Check actual checkpoint compatibility and reproducing saved validation probabilities.
# Reproduction tolerance allows minor FP16/library effects; test inference uses uniform FP32.
print("\n===== STRICT CHECKPOINT AND VALIDATION CHECK =====",flush=True)
vbatch=torch.from_numpy(np.array(X["val"][:64],copy=True)).float().to(device)
manifest_models=[]
checks=[]
for spec in specs:
    for key in ["path","vpath","tpath"]:
        assert spec[key].is_file(),f"Missing {spec[key]}"
    np.testing.assert_array_equal(np.load(spec["tpath"]),Y["val"])
    reference=np.load(spec["vpath"])
    assert reference.shape==Y["val"].shape and np.isfinite(reference).all()
    assert ((reference>=0)&(reference<=1)).all()
    model=load_model(spec)
    with torch.inference_mode():
        with torch.autocast(device_type="cuda",enabled=spec["model"].startswith("A")):
            logits=model(vbatch)
        p=torch.sigmoid(logits.float()).cpu().numpy()
    assert p.shape==(64,5) and np.isfinite(p).all()
    error=np.abs(p-reference[:64])
    assert error.mean()<=0.002 and error.max()<=0.025,(
        f"Checkpoint validation reproduction failed: {spec['name']}: mean={error.mean():.6f}, max={error.max():.6f}"
    )
    checks.append({"Model":spec["name"],"ValidationMeanAbsError":float(error.mean()),"ValidationMaxAbsError":float(error.max()),"Status":"PASS"})
    manifest_models.append({"name":spec["name"],"model":spec["model"],"seed":spec["seed"],"parameters":spec["params"],
                            "checkpoint":str(spec["path"].relative_to(BASE)),"sha256":sha256(spec["path"])})
    print(f"{spec['name']}: PASS, max validation error {float(error.max()):.6f}",flush=True)
    del model
pd.DataFrame(checks).to_csv(OUT/"checkpoint_validation_check.csv",index=False)

# Lock protocol before first test inference. Keep existing lock on reruns; never silently change it.
protocol={
    "dataset":"PTB-XL v1.0.3; 100 Hz; five diagnostic superclasses",
    "class_order":classes,
    "primary_subset":{"name":"pilot-unexposed internal fold 10","records":2045,"patients":1789},
    "secondary_subset":{"name":"full fold 10; descriptive due to prior pilot exposure","records":2158,"patients":1877},
    "exclusion_rule":"Exclude every test record of any patient in the original pilot metadata; 113 records excluded.",
    "checkpoint_selection":"Saved best validation macro AUROC checkpoint for every run. No selection using test results.",
    "threshold":0.5,
    "threshold_rule":">=",
    "precision":"FP32 inference for all models, no autocast, no TF32",
    "batch_size":64,
    "metrics":["macro AUROC (primary metric)","macro average precision","macro F1 at 0.5","per-class AUROC/AP/F1"],
    "seed_summary":"Arithmetic mean and sample SD of test metrics across seeds 42, 123, 2026 for each A00-A05; no ranking-based model selection.",
    "fixed_ensembles":{"M12":["M09","M10","M11"],"M09+M11":["M09","M11"],"weights":"equal arithmetic probability means"},
    "paired_bootstrap":{"cluster":"patient_id","replicates":2000,"rng_seed":42,"interval":"95% percentile; paired shared resamples; exploratory conditional on fitted models","comparisons":[["M12","M09"],["M12","M09+M11"],["A04_seed42","A00_seed42"]]},
    "planned_robustness":{"subset":"pilot-unexposed internal test","models":["M09","M10","M11","M12","M09+M11","A00_seed42","A04_seed42"],"noise_types":["Gaussian","sinusoidal baseline wander 0.33 Hz","band-limited EMG-like noise 20-45 Hz"],"snr_db":[20,10,5],"rng_seed":42,"amplitude_rule":"per-record/lead centered signal RMS divided by target amplitude ratio; identical perturbations for all models; synthetic stress test, not clinical or external validation"},
    "planned_latency":{"models":["M09","M10","M11","M12","M09+M11","A00_seed42","A04_seed42"],"batch_sizes":[1,64],"precision":"FP32","warmup_iterations":20,"timed_iterations":50,"device_timing":"GPU synchronization before and after each timed pass; include sigmoid/probability averaging, exclude data transfer"},
    "test_manifest_sha256":sha256(OUT/"test_record_manifest.csv"),
    "X_test_sha256":sha256(CACHE/"X_test.npy"),
    "y_test_sha256":sha256(CACHE/"y_test.npy"),
    "model_manifest":manifest_models
}
lock=OUT/"locked_native_test_protocol.json"
if lock.exists():
    assert json.loads(lock.read_text())==protocol,"Existing test protocol differs; stop and inspect before continuing."
else:
    lock.write_text(json.dumps(protocol,indent=2,sort_keys=True))
print("\nPROTOCOL LOCKED:",lock,flush=True)
print("Evaluation starting; no test-based model selection.",flush=True)
# All checks successful. Evaluate all fixed models on exactly the same ordered test records.
# Cache every native probability array, then calculate metrics only after all are present.
xt=torch.from_numpy(np.array(X["test"],copy=True)).float()
loader=DataLoader(TensorDataset(xt),batch_size=64,shuffle=False,pin_memory=True,num_workers=0)
preds={}
for spec in specs:
    model=load_model(spec)
    outputs=[]
    with torch.inference_mode():
        for (xb,) in loader:
            logits=model(xb.to(device,non_blocking=True))
            outputs.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs=np.concatenate(outputs,axis=0)
    assert probs.shape==Y["test"].shape and np.isfinite(probs).all()
    assert ((probs>=0)&(probs<=1)).all()
    preds[spec["name"]]=probs
    np.save(PRED/(spec["name"]+"_probabilities.npy"),probs)
    print("Native test inference complete:",spec["name"],flush=True)
    del model
preds["M12"]=(preds["M09"]+preds["M10"]+preds["M11"])/3
preds["M09+M11"]=(preds["M09"]+preds["M11"])/2
for name in ["M12","M09+M11"]:
    np.save(PRED/(name+"_probabilities.npy"),preds[name])
np.save(PRED/"test_targets.npy",Y["test"])
np.save(PRED/"test_ecg_ids.npy",manifest.ecg_id.to_numpy(dtype=np.int64))
np.save(PRED/"test_patient_ids.npy",manifest.patient_id.to_numpy(dtype=np.int64))
np.save(PRED/"pilot_unexposed_mask.npy",clean)

def measures(yt,yp):
    return {"AUROC":roc_auc_score(yt,yp,average="macro"),
            "AP":average_precision_score(yt,yp,average="macro"),
            "F1":f1_score(yt,yp>=0.5,average="macro",zero_division=0)}
rows=[]
perclass=[]
spec_lookup={s["name"]:s for s in specs}
for subset,mask in [("pilot_unexposed",clean),("full_fold10",np.ones(len(clean),dtype=bool))]:
    yt=Y["test"][mask]
    assert np.all(yt.sum(0)>0) and np.all(yt.sum(0)<len(yt))
    for name,p in preds.items():
        yp=p[mask]
        spec=spec_lookup.get(name,{})
        row={"Subset":subset,"Model":name,"ID":spec.get("model",name),"Seed":spec.get("seed",42),
             "Records":len(yt),"Patients":manifest.loc[mask,"patient_id"].nunique()}
        rows.append(dict(row,**measures(yt,yp)))
        for i,c in enumerate(classes):
            perclass.append(dict(row,Class=c,Positives=int(yt[:,i].sum()),**{
                "AUROC":roc_auc_score(yt[:,i],yp[:,i]),
                "AP":average_precision_score(yt[:,i],yp[:,i]),
                "F1":f1_score(yt[:,i],yp[:,i]>=0.5,zero_division=0)
            }))
results=pd.DataFrame(rows)
results.to_csv(OUT/"native_test_results.csv",index=False)
pd.DataFrame(perclass).to_csv(OUT/"native_test_per_class.csv",index=False)
abl=results[results.ID.isin(params)]
summary=abl.groupby(["Subset","ID"],sort=True).agg(
    Seeds=("Seed","nunique"),AUROC_Mean=("AUROC","mean"),AUROC_SD=("AUROC","std"),
    AP_Mean=("AP","mean"),AP_SD=("AP","std"),F1_Mean=("F1","mean"),F1_SD=("F1","std")
).reset_index()
assert (summary.Seeds==3).all()
summary.to_csv(OUT/"native_test_multiseed_summary.csv",index=False)
cols=["Model","AUROC","AP","F1"]
for subset in ["pilot_unexposed","full_fold10"]:
    print(f"\n===== NATIVE TEST: {subset} =====")
    print(results[(results.Subset==subset)&~results.ID.isin(params)][cols].round(6).to_string(index=False))
    print(f"\n===== THREE-SEED ABLATION: {subset} =====")
    print(summary[summary.Subset==subset].drop(columns="Subset").round(6).to_string(index=False))

print("\nFINAL NATIVE TEST COMPLETED")
print("Saved to:",OUT)
print("NEXT: patient-clustered paired bootstrap from saved predictions. No retraining.")
