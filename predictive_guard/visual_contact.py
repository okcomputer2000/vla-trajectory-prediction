"""Local image-derived material priors and conservative contact interpretation."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch


DESCRIPTIONS = {
    'fabric': ('a photograph of a soft cloth curtain made of thin flexible fabric',
               'a picture of a hanging textile sheet with folds'),
    'ceramic': ('a photograph of a rigid ceramic flower pot with soil and a plant',
                'a picture of a heavy terracotta planter'),
    'metal': ('a photograph of a rigid metal object', 'a picture of a metal fan'),
    'glass': ('a photograph of a fragile glass object','a picture of a glass container'),
    'wood': ('a photograph of a rigid wooden object','a picture of a wooden table'),
    'plastic': ('a photograph of a rigid plastic object','a picture of a plastic container'),
    'other': ('a photograph of an unrecognizable object','a picture of a robot arm and an empty workspace'),
}


@dataclass(frozen=True)
class MaterialPrior:
    material: str
    score_margin: float
    similarity: float
    ambiguous: bool
    compliance: str
    mass_prior_kg: tuple[float,float] | None
    evidence: str
    mass_is_measured: bool = False
    learned_mass_prior: bool = False


class VisualContactModel:
    def __init__(self, checkpoint=Path('models/clip-vit-base-patch32'), device='cpu', property_checkpoint=None):
        from transformers import CLIPModel, CLIPProcessor
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(checkpoint,local_files_only=True)
        self.model = CLIPModel.from_pretrained(checkpoint,local_files_only=True).to(device).eval()
        self.categories = list(DESCRIPTIONS)
        prompts = [description for descriptions in DESCRIPTIONS.values() for description in descriptions]
        tokens = self.processor(text=prompts,return_tensors='pt',padding=True)
        with torch.inference_mode():
            text = self.model.get_text_features(**{name:value.to(device) for name,value in tokens.items()})
            text = torch.nn.functional.normalize(text,dim=-1).reshape(len(self.categories),2,-1).mean(1)
            self.text = torch.nn.functional.normalize(text,dim=-1)
        self.properties = None
        self.property_domain = None
        if property_checkpoint is not None:
            saved = torch.load(property_checkpoint,map_location=device,weights_only=True)
            self.properties = VisualPropertyHead().to(device).eval()
            self.properties.load_state_dict(saved['state_dict'])
            if 'embedding_prototypes' in saved:
                self.property_domain = (saved['embedding_prototypes'].to(device),saved['embedding_radii'].to(device))

    @torch.inference_mode()
    def infer(self, image, crop=None):
        from PIL import Image
        image = Image.fromarray(np.asarray(image,dtype=np.uint8))
        if crop is not None:
            left,top,right,bottom = crop
            if min(right-left,bottom-top)<16:
                return MaterialPrior('unknown',0.,0.,True,'unknown',None,'visual region too small')
            image = image.crop((left,top,right,bottom))
        tensor = self.processor(images=image,return_tensors='pt')['pixel_values'].to(self.device)
        embedding = torch.nn.functional.normalize(self.model.get_image_features(pixel_values=tensor),dim=-1)
        similarities = (embedding @ self.text.T)[0]
        values,order = similarities.topk(2)
        category = self.categories[int(order[0])]
        margin = float(values[0]-values[1])
        ambiguous = margin<.025 or float(values[0])<.22 or category=='other'
        mass_priors = dict(fabric=(.02,3.),ceramic=(.1,20.),metal=(.05,30.),glass=(.03,15.),wood=(.05,50.),plastic=(.01,10.))
        compliance = 'flexible' if category=='fabric' else 'rigid'
        prior = MaterialPrior(category if not ambiguous else 'unknown',margin,float(values[0]),ambiguous,
            compliance if not ambiguous else 'unknown',mass_priors.get(category) if not ambiguous else None,
            'local CLIP image/text similarity; broad category mass prior, not a measurement or calibrated probability')
        if self.properties is not None and float(values[0])>.22:
            properties = self.properties(embedding)[0]
            probabilities = properties[:2].softmax(-1)
            confidence, learned = probabilities.max(0)
            semantic = ('fabric','ceramic')[int(learned)]
            supported = semantic==category
            if self.property_domain is not None:
                prototypes,radii = self.property_domain
                supported = float(1-embedding[0]@prototypes[int(learned)])<=float(radii[int(learned)])
            if float(confidence)>.9 and supported:
                deviation = properties[3].clamp(-2,2).exp().clamp(min=.35)
                mass_range = (float((properties[2]-1.96*deviation).exp()),float((properties[2]+1.96*deviation).exp()))
                prior = MaterialPrior(semantic,margin,float(values[0]),False,
                    'flexible' if semantic=='fabric' else 'rigid',mass_range,
                    'local frozen CLIP plus simulation-trained material/log-mass head; conditional mass prior, not a measurement',
                    learned_mass_prior=True)
        return prior


class VisualPropertyHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.network = torch.nn.Sequential(torch.nn.Linear(512,64),torch.nn.SiLU(),torch.nn.Linear(64,4))

    def forward(self, embedding):
        return self.network(embedding)


def contact_decision(prior, intersects, relative_speed_mps, soft_contact_allowed=False,
                     entanglement_excluded=False, geometry_uncertainty_m=.02):
    if not np.isfinite(relative_speed_mps) or relative_speed_mps<0 or not np.isfinite(geometry_uncertainty_m) or geometry_uncertainty_m<0:
        return dict(status='unknown',reason='invalid contact speed or geometric uncertainty')
    if not intersects:
        return dict(status='safe',reason='no conflict in the supplied predicted geometry',scope='observed geometry only')
    if prior.ambiguous or geometry_uncertainty_m>.05:
        return dict(status='unknown',reason='material or predicted contact geometry insufficiently certain')
    if prior.compliance=='rigid':
        return dict(status='risk',reason='predicted contact with a visually rigid object; mass is unmeasured',
                    mass_prior_kg=prior.mass_prior_kg,relative_speed_mps=relative_speed_mps)
    if soft_contact_allowed and entanglement_excluded and relative_speed_mps<.15:
        return dict(status='safe',reason='task permits slow compliant contact and entanglement is separately excluded',
                    scope='conditional contact rule; not a general fabric safety proof')
    return dict(status='unknown',reason='flexible fabric still requires speed, entanglement and task-contact checks')
