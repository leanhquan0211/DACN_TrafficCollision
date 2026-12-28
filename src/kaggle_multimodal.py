"""Kaggle-only frozen spatial + causal-video embeddings. No local execution."""
from __future__ import annotations
from collections import deque
import base64
import hashlib
import time
from pathlib import Path
from fractions import Fraction

from src.training_platform_guard import require_kaggle_compute
from src.scene_visual_features import selected_frames,WEIGHT_SHA256

SPATIAL_DIM=1792
VIDEO_DIM=1024
EXPERT_DIM=1025
DIMENSIONS=3844
CLEAN_EXPERT_SHA256='7caf2c19bb75c2d36e78d4de8886fc33e76af3819d8c488728c25e2e722c9929'


class CausalMultimodalEncoder:
    def __init__(self,weight,device='cuda:0',app_weight=None):
        require_kaggle_compute()
        import torch
        from torch import nn
        from ultralytics import YOLO
        from torchvision.models.video import mc3_18,MC3_18_Weights
        with Path(weight).open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
        if digest!=WEIGHT_SHA256:raise ValueError('Generic COCO checkpoint mismatch')
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        self.device=torch.device(device);self.detector=YOLO(str(weight)).model.to(self.device).float().eval()
        self.layers=list(self.detector.model)[:10]
        if not all(layer.f==-1 for layer in self.layers):raise ValueError('Unexpected backbone links')
        weights=MC3_18_Weights.KINETICS400_V1;video=mc3_18(weights=weights,progress=False)
        self.video_features=None
        def capture_video(module,inputs,output):self.video_features=output
        video.layer4.register_forward_hook(capture_video)
        self.video=nn.Sequential(*list(video.children())[:-1]).to(self.device).float().eval()
        preset=weights.transforms();self.mean=torch.tensor(preset.mean,device=self.device).view(1,3,1,1)
        self.std=torch.tensor(preset.std,device=self.device).view(1,3,1,1)
        self.weight_url=weights.url
        self.weight_path=Path(torch.hub.get_dir())/'checkpoints'/weights.url.rsplit('/',1)[-1]
        for module in [self.detector,self.video]:
            for parameter in module.parameters():parameter.requires_grad_(False)
        self.app=None;self.app_features=None
        if app_weight is not None:
            with Path(app_weight).open('rb') as handle:app_sha=hashlib.file_digest(handle,'sha256').hexdigest()
            if app_sha!=CLEAN_EXPERT_SHA256:raise ValueError('Only source-clean control expert allowed; legacy B0 is excluded')
            self.app=YOLO(str(app_weight)).model.to(self.device).float().eval()
            for parameter in self.app.parameters():parameter.requires_grad_(False)
            def capture(module,inputs,output):self.app_features=output
            self.app.model[9].register_forward_hook(capture)

    def encode_batch(self,frames,clips):
        import numpy as np
        import torch
        from torch.nn import functional as F
        count=len(frames)
        if not 1<=count<=4:raise ValueError('Fixed batch4; pad final partial batch')
        padded=list(frames)+[frames[-1]]*(4-count);padded_clips=list(clips)+[clips[-1]]*(4-count)
        array=np.stack([np.frombuffer(raw,np.uint8).reshape(960,960,3)[...,::-1].copy() for raw in padded])
        full=torch.from_numpy(array).permute(0,3,1,2).contiguous().to(self.device).float().div_(255.)
        x=F.interpolate(full,size=(640,640),mode='bilinear',align_corners=False)
        pools=[]
        with torch.inference_mode():
            for index,layer in enumerate(self.layers):
                x=layer(x)
                if index in [4,6,9]:pools.append(F.adaptive_avg_pool2d(x,(2,2)).flatten(1))
            spatial=torch.cat(pools,dim=1)
            self.video_features=None;context=self.video(torch.stack(padded_clips)).flatten(1)
            if self.video_features is None:raise ValueError('Video final feature hook missing')
            recent=self.video_features[:,:,-1].mean(dim=(-1,-2))
            video=torch.cat([context,recent],dim=1)
            expert=torch.zeros(4,EXPERT_DIM,device=self.device)
            if self.app is not None:
                self.app_features=None;prediction=self.app(full)
                if isinstance(prediction,tuple):prediction=prediction[0]
                if prediction.ndim!=3 or prediction.shape[1]!=5 or self.app_features is None:raise ValueError('Unexpected clean expert output')
                mean=F.adaptive_avg_pool2d(self.app_features,(1,1)).flatten(1)
                maximum=F.adaptive_max_pool2d(self.app_features,(1,1)).flatten(1)
                dense_peak=prediction[:,4:,:].amax(dim=(1,2),keepdim=False)[:,None]
                expert=torch.cat([mean,maximum,dense_peak],dim=1)
                if expert.shape[1]!=EXPERT_DIM:raise ValueError('Expert feature layout differs')
            result=torch.cat([spatial,video,expert],dim=1)[:count].cpu().numpy()
        if result.shape!=(count,DIMENSIONS-3) or not np.isfinite(result).all():raise ValueError('Embedding shape/nonfinite')
        return result

    def video_frame(self,raw):
        import numpy as np
        import torch
        from torch.nn import functional as F
        array=np.frombuffer(raw,np.uint8).reshape(960,960,3)[...,::-1].copy()
        with torch.inference_mode():
            rgb=torch.from_numpy(array).permute(2,0,1).to(self.device).float().div_(255.)[None]
            rgb=F.interpolate(rgb,size=(112,112),mode='bilinear',align_corners=False)
            return ((rgb-self.mean)/self.std)[0]


def extract_record(item,path,encoder,verify_single_current=False):
    require_kaggle_compute()
    import numpy as np
    import torch
    with Path(path).open('rb') as handle:media_sha=hashlib.file_digest(handle,'sha256').hexdigest()
    if media_sha!=item['declared_media_sha256']:raise ValueError('Media SHA mismatch '+item['video_id'])
    indices=[];timestamps=[];source_times=[];raw_batch=[];clip_batch=[];features=[];clock=[];history=deque(maxlen=16);pixel_sha=hashlib.sha256();metadata=None;stream_checks=[]
    def flush():
        batch=encoder.encode_batch(raw_batch,clip_batch)
        if verify_single_current and len(stream_checks)<3:
            start=time.monotonic();single=encoder.encode_batch(raw_batch[:1],clip_batch[:1]);elapsed=time.monotonic()-start
            difference=float(np.max(np.abs(single[0]-batch[0])));identical=bool(np.array_equal(single[0].astype('<f2'),batch[0].astype('<f2')))
            stream_checks.append(dict(fp32_feature_max_delta=difference,quantized_features_identical=identical,current_frame_only_padded4_latency_s=elapsed))
            if difference>1e-5 or not identical:raise ValueError('Batch cache vs current-frame-only feature contract differs before full extraction')
        return batch
    for index,t,raw,metadata in selected_frames(path,size=960):
        history.append((t,encoder.video_frame(raw)));clip=[frame for _,frame in history]
        clip=[clip[0]]*(16-len(clip))+clip
        clip_batch.append(torch.stack(clip).permute(1,0,2,3));raw_batch.append(raw)
        clock.append([t-source_times[-1] if source_times else 0.,t-history[0][0],len(history)/16.])
        indices.append(index);timestamps.append(round(t,6));source_times.append(t);pixel_sha.update(raw)
        if len(raw_batch)==4:features.append(flush());raw_batch=[];clip_batch=[]
    if raw_batch:features.append(flush())
    if not features:raise ValueError('No selected frames')
    values=np.concatenate([np.concatenate(features,axis=0),np.array(clock,dtype=np.float32)],axis=1).astype('<f2')
    if values.shape!=(len(indices),DIMENSIONS) or not np.isfinite(values).all():raise ValueError('Stored features invalid')
    ticks=metadata['native_pts_ticks'];base=Fraction(metadata['stream']['time_base'])
    if item.get('declared_frames') and len(ticks)!=int(item['declared_frames']):raise ValueError('Native decoded count differs '+item['video_id'])
    native_pts=[round(float((tick-ticks[0])*base),6) for tick in ticks]
    if any(abs(native_pts[i]-t)>1e-6 for i,t in zip(indices,timestamps)):raise ValueError('Sample/native PTS mismatch')
    return dict(schema='kaggle_multimodal_cleanexpert_f16_v3',video_id=item['video_id'],role=item['role'],source=item['source'],status=item['status'],provenance=item['provenance'],
        media_sha256=media_sha,point_timestamp_s=item.get('point_timestamp_s'),declared_duration_s=item.get('declared_duration_s'),
        frame_indices=indices,timestamps_s=timestamps,source_timestamps_s=source_times,native_pts_s=native_pts,native_frames=len(ticks),feature_shape=list(values.shape),feature_dtype='<f2',
        features_f16_b64=base64.b64encode(values.tobytes()).decode('ascii'),resized_bgr_concat_sha256=pixel_sha.hexdigest(),
        weight_sha256=WEIGHT_SHA256,video_weight_url=encoder.weight_url,clean_expert_sha256=CLEAN_EXPERT_SHA256 if encoder.app is not None else None,source_color=metadata['color'],source_time_base=metadata['stream']['time_base'],
        sampling='causal minspacing0.125s, no GT/EOF insertions',video_context='past16 sampled frames, startup repeat oldest, current frame included; no future',
        runtime_device=str(encoder.device),model_gradients=False,
        pixel_preprocessing='FFmpeg metadataSDR matrix/range +bicubic fit960 BGRpad114; COCO bilinear640, cleanB0960, video fullscene112 officialnormalization',
        feature_producer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        streaming_current_frame_checks=stream_checks,
        streaming_policy='Cache extraction batches4 independent observations; deployment may pass ONE current observation and repeat it to fixedbatch4. Pilot verifies byte-identical quantized features, so no waiting for future source frames is required.')
