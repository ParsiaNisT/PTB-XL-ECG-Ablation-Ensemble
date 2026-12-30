"""PTB-XL final synthetic noise stress test and synchronized GPU latency.
Uses the original architecture source and the already locked native-test protocol.
No retraining, threshold tuning, or test-based model selection.
"""
from pathlib import Path
import json, hashlib, random, time, sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.signal import butter, sosfiltfilt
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


def centered_rms(x):
    z=x-x.mean(axis=-1,keepdims=True,dtype=np.float64).astype(np.float32)
    return np.sqrt(np.mean(z*z,axis=-1,keepdims=True,dtype=np.float64)).astype(np.float32)

def unit_noise(shape, kind, seed):
    # Independent deterministic stream per noise type, shared by every model and SNR.
    rng=np.random.default_rng(np.random.SeedSequence([seed,kind]))
    if kind==1:
        phase=rng.uniform(0,2*np.pi,size=(*shape[:-1],1)).astype(np.float32)
        t=np.arange(shape[-1],dtype=np.float32)/100
        noise=np.sin(2*np.pi*0.33*t+phase).astype(np.float32)
    else:
        noise=rng.standard_normal(shape,dtype=np.float32)
        if kind==2:
            sos=butter(4,[20,45],btype="bandpass",fs=100,output="sos")
            # Zero-phase 4th-order Butterworth band-pass; reflection padding.
            for start in range(0,len(noise),128):
                noise[start:start+128]=sosfiltfilt(sos,noise[start:start+128],axis=-1).astype(np.float32)
    noise-=noise.mean(axis=-1,keepdims=True)
    denom=centered_rms(noise)
    assert np.isfinite(denom).all() and (denom>0).all()
    noise/=denom
    return noise

def apply_snr(signal, signal_rms, noise, snr_db):
    scale=signal_rms/(10.0**(snr_db/20.0))
    corrupted=(signal+noise*scale).astype(np.float32)
    # Verify measured SNR on nonconstant leads. Signal RMS is centered.
    actual_noise_rms=centered_rms(corrupted-signal)
    valid=(signal_rms[...,0]>1e-8)&(actual_noise_rms[...,0]>0)
    measured=20*np.log10(signal_rms[...,0][valid]/actual_noise_rms[...,0][valid])
    if not len(measured):
        raise AssertionError("No nonconstant leads for SNR check")
    errors=np.abs(measured-snr_db)
    assert np.median(errors)<0.02 and np.percentile(errors,99)<0.15, "Corruption SNR verification failed"
    return corrupted,float(np.median(measured)),int(valid.sum()),float(np.percentile(errors,99)),float(errors.max())

BASE=Path("/content/drive/MyDrive/ECG_Research")
ROOT=BASE/"Final_Evaluation"
PRED=ROOT/"Native_Test_Predictions"
OUT=ROOT/"Robustness_And_Latency"
OUT.mkdir(exist_ok=True,parents=True)
CACHE=OUT/"Corrupted_Predictions"
CACHE.mkdir(exist_ok=True)
lock=ROOT/"locked_native_test_protocol.json"
protocol=json.loads(lock.read_text())
lock_hash=sha256(lock)
plan=protocol["planned_robustness"]
latplan=protocol["planned_latency"]
assert plan["subset"]=="pilot-unexposed internal test"
assert plan["snr_db"]==[20,10,5]
assert plan["noise_types"]==["Gaussian","sinusoidal baseline wander 0.33 Hz","band-limited EMG-like noise 20-45 Hz"]
assert latplan["batch_sizes"]==[1,64] and latplan["warmup_iterations"]==20 and latplan["timed_iterations"]==50
assert torch.cuda.is_available(),"GPU is not connected."
device=torch.device("cuda")
torch.backends.cudnn.benchmark=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
assert protocol["precision"]=="FP32 inference for all models, no autocast, no TF32"
assert sha256(BASE/"Processed"/"X_test.npy")==protocol["X_test_sha256"]
assert sha256(BASE/"Processed"/"y_test.npy")==protocol["y_test_sha256"]
assert sha256(ROOT/"test_record_manifest.csv")==protocol["test_manifest_sha256"]
manifest=pd.read_csv(ROOT/"test_record_manifest.csv")
mask=np.load(PRED/"pilot_unexposed_mask.npy").astype(bool)
assert np.array_equal(mask,~manifest.pilot_exposed.to_numpy())
assert mask.sum()==2045 and manifest.loc[mask,"patient_id"].nunique()==1789
yt_all=np.load(BASE/"Processed"/"y_test.npy")
assert np.array_equal(yt_all,np.load(PRED/"test_targets.npy"))
yt=yt_all[mask]
assert np.all(yt.sum(0)>0) and np.all(yt.sum(0)<len(yt))
x=np.asarray(np.load(BASE/"Processed"/"X_test.npy",mmap_mode="r")[mask],dtype=np.float32)
assert x.shape==(2045,12,1000) and np.isfinite(x).all()
signal_rms=centered_rms(x)

# Every architecture is restored from its locked checkpoint and verified by SHA256.
names=plan["models"]
assert names==latplan["models"]
individuals=["M09","M10","M11","A00_seed42","A04_seed42"]
nets={}
parameter_counts={}
for m in protocol["model_manifest"]:
    if m["name"] not in individuals: continue
    spec={"name":m["name"],"model":m["model"],"seed":m["seed"],
          "params":m["parameters"],"path":BASE/m["checkpoint"]}
    assert sha256(spec["path"])==m["sha256"],f"Checkpoint changed: {spec['name']}"
    nets[spec["name"]]=load_model(spec)
    parameter_counts[spec["name"]]=m["parameters"]
    print("Locked checkpoint restored:",spec["name"],flush=True)
assert set(nets)==set(individuals)
combinations={"M12":["M09","M10","M11"],"M09+M11":["M09","M11"]}
for n,members in combinations.items():
    parameter_counts[n]=sum(parameter_counts[m] for m in members)
native={}
for n in names:
    p=np.load(PRED/f"{n}_probabilities.npy")
    assert p.shape==yt_all.shape and np.isfinite(p).all()
    assert ((p>=0)&(p<=1)).all()
    native[n]=p[mask]

def measures(y,p):
    return {"AUROC":roc_auc_score(y,p,average="macro"),
            "AP":average_precision_score(y,p,average="macro"),
            "F1":f1_score(y,p>=0.5,average="macro",zero_division=0)}

native_scores={n:measures(yt,native[n]) for n in names}
# Explicitly check results agree with the previously saved native test table.
native_table=pd.read_csv(ROOT/"native_test_results.csv")
native_table=native_table[native_table.Subset=="pilot_unexposed"].set_index("Model")
for n in names:
    for m in native_scores[n]:
        assert np.isclose(native_scores[n][m],native_table.loc[n,m],atol=1e-10)

# Record exact implementation choices and hardware.
details={"protocol_sha256":lock_hash,"sampling_hz":100,
         "noise_seed_stream":"numpy SeedSequence([42, noise_index]), noise index 0 Gaussian, 1 baseline, 2 EMG",
         "noise_normalization":"subtract temporal mean, normalize each record and lead to unit centered RMS; same realization across SNR levels and models",
         "baseline":"0.33 Hz sinusoid with independent uniform random phase per record and lead",
         "emg":"scipy.signal.butter(4, [20,45], btype=bandpass, fs=100, output=sos); scipy.signal.sosfiltfilt",
         "amplitude":"centered per-record/per-lead signal RMS * 10^(-SNR/20); no post-corruption renormalization; zero centered RMS receives no added noise",
         "snr_db":plan["snr_db"],"threshold":0.5,"noise_subset_records":len(yt),
         "latency":"synchronized wall-clock forward pass; data already on GPU; sigmoid included; sequential ensemble members and arithmetic average included; no disk or host-device transfers",
         "gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"cuda":torch.version.cuda,
         "numpy":np.__version__}
import scipy
details["scipy"]=scipy.__version__
details_file=OUT/"implementation_and_environment.json"
# Allow a resume on a different GPU, but do not reuse old latency measurements.
if details_file.exists():
    old=json.loads(details_file.read_text())
    for k in ["protocol_sha256","sampling_hz","noise_seed_stream","noise_normalization","baseline","emg","amplitude","snr_db","threshold","noise_subset_records","numpy","scipy"]:
        assert old[k]==details[k],f"Stress-test implementation changed: {k}"
details_file.write_text(json.dumps(details,indent=2,sort_keys=True))

@torch.inference_mode()
def forward_probs(name,batch):
    if name not in combinations:
        return torch.sigmoid(nets[name](batch).float())
    components=[torch.sigmoid(nets[m](batch).float()) for m in combinations[name]]
    return torch.stack(components,dim=0).mean(dim=0)

# Latency measurements: fixed data, 20 warm-ups, 50 synchronized passes per model and batch size.
print("\n===== FINAL INFERENCE LATENCY =====",flush=True)
latency=[]
raw_timings=[]
for batch_size in latplan["batch_sizes"]:
    batch=torch.from_numpy(x[:batch_size]).to(device)
    for name in latplan["models"]:
        for _ in range(latplan["warmup_iterations"]):
            _=forward_probs(name,batch)
        torch.cuda.synchronize()
        durations=[]
        for i in range(latplan["timed_iterations"]):
            torch.cuda.synchronize()
            start=time.perf_counter()
            _=forward_probs(name,batch)
            torch.cuda.synchronize()
            ms=(time.perf_counter()-start)*1000.0
            durations.append(ms)
            raw_timings.append({"Model":name,"Batch_Size":batch_size,"Iteration":i+1,"Latency_ms":ms})
        a=np.array(durations)
        row={"Model":name,"Batch_Size":batch_size,"Parameters":parameter_counts[name],
             "Mean_ms":float(a.mean()),"Median_ms":float(np.median(a)),"SD_ms":float(a.std(ddof=1)),
             "P95_ms":float(np.percentile(a,95)),"Records_per_second":float(batch_size/(a.mean()/1000))}
        latency.append(row)
        print(f"{name}, batch {batch_size}: median={row['Median_ms']:.3f} ms, mean={row['Mean_ms']:.3f} ms",flush=True)
        pd.DataFrame(latency).to_csv(OUT/"latency_results.csv",index=False)
        pd.DataFrame(raw_timings).to_csv(OUT/"latency_raw_timings.csv",index=False)
    del batch
print("LATENCY COMPLETED",flush=True)

# Generate all conditions without retraining. Native probabilities serve as the baseline.
@torch.inference_mode()
def predict_condition(arr):
    # Fixed order, identical input to every model, FP32.
    dataset=TensorDataset(torch.from_numpy(arr))
    loader=DataLoader(dataset,batch_size=protocol["batch_size"],shuffle=False,num_workers=0,pin_memory=True)
    chunks={m:[] for m in individuals}
    for (batch,) in loader:
        batch=batch.to(device,non_blocking=True)
        for m in individuals:
            chunks[m].append(forward_probs(m,batch).cpu().numpy())
    out={m:np.concatenate(chunks[m],axis=0) for m in individuals}
    for n,mem in combinations.items():
        out[n]=sum(out[m] for m in mem)/len(mem)
    for n in names:
        assert out[n].shape==yt.shape and np.isfinite(out[n]).all()
        assert ((out[n]>=0)&(out[n]<=1)).all()
    return out

noise_rows=[]
perclass=[]
snr_audit=[]
print("\n===== FINAL NOISE ROBUSTNESS =====",flush=True)
for kind,noise_name in enumerate(plan["noise_types"]):
    noise=unit_noise(x.shape,kind,int(plan["rng_seed"]))
    for db in plan["snr_db"]:
        path=CACHE/f"noise_{kind}_snr_{db}.npz"
        xn,achieved,valid_leads,p99_error,max_error=apply_snr(x,signal_rms,noise,db)
        if path.exists():
            with np.load(path,allow_pickle=False) as data:
                assert data["lock_hash"].item()==lock_hash
                probabilities={n:data[n] for n in names}
                provenance=json.loads(data["provenance"].item())
            print(f"Restored cached condition: {noise_name}, {db} dB",flush=True)
        else:
            print(f"Evaluating {noise_name}, SNR {db} dB ...",flush=True)
            probabilities=predict_condition(xn)
            temp=path.with_suffix(".tmp.npz")
            provenance={"GPU":str(details["gpu"]),"Torch":str(details["torch"]),"CUDA":str(details["cuda"])}
            np.savez_compressed(temp,lock_hash=np.array(lock_hash),provenance=np.array(json.dumps(provenance)),**probabilities)
            temp.replace(path)
        del xn
        snr_audit.append({"Noise":noise_name,"SNR_dB":db,"Median_Achieved_SNR_dB":achieved,"Record_Leads_With_Measurable_SNR":valid_leads,"P99_Absolute_SNR_Error_dB":p99_error,"Max_Absolute_SNR_Error_dB":max_error,**provenance})
        for n in names:
            p=probabilities[n]
            assert p.shape==yt.shape and np.isfinite(p).all()
            assert ((p>=0)&(p<=1)).all()
            metrics=measures(yt,p)
            noise_rows.append({"Model":n,"Noise":noise_name,"SNR_dB":db,**metrics,
                               **provenance,"Native_AUROC":native_scores[n]["AUROC"],
                               "AUROC_Drop_pp":100*(native_scores[n]["AUROC"]-metrics["AUROC"]),
                               "AP_Drop_pp":100*(native_scores[n]["AP"]-metrics["AP"]),
                               "F1_Drop_pp":100*(native_scores[n]["F1"]-metrics["F1"])})
            for i,c in enumerate(protocol["class_order"]):
                perclass.append({"Model":n,"Noise":noise_name,"SNR_dB":db,"Class":c,
                                 "AUROC":roc_auc_score(yt[:,i],p[:,i]),
                                 "AP":average_precision_score(yt[:,i],p[:,i]),
                                 "F1":f1_score(yt[:,i],p[:,i]>=0.5,zero_division=0)})
        pd.DataFrame(noise_rows).to_csv(OUT/"noise_robustness_results.csv",index=False)
        pd.DataFrame(perclass).to_csv(OUT/"noise_per_class.csv",index=False)
        pd.DataFrame(snr_audit).to_csv(OUT/"noise_snr_audit.csv",index=False)
        print("Condition saved:",noise_name,db,"dB",flush=True)
    del noise

noise_df=pd.DataFrame(noise_rows)
assert len(noise_df)==63
assert len(latency)==14
print("\n===== LATENCY SUMMARY (ms) =====")
print(pd.DataFrame(latency)[["Model","Batch_Size","Parameters","Mean_ms","Median_ms","P95_ms","Records_per_second"]].round(4).to_string(index=False))
print("\n===== AUROC DROP IN PERCENTAGE POINTS =====")
table=noise_df.pivot(index="Model",columns=["Noise","SNR_dB"],values="AUROC_Drop_pp")
print(table.round(4).to_string())
print("\n===== MEASURED SNR AUDIT =====")
print(pd.DataFrame(snr_audit).round(4).to_string(index=False))
print("\nALL ROBUSTNESS AND LATENCY EXPERIMENTS COMPLETED")
print("Saved to:",OUT)
