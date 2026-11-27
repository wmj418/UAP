import torch

from .model_retrieval import ALBEF
from .vit import interpolate_pos_embed
from .clip import clip
from .tokenization_bert import BertTokenizer
from transformers import BertForMaskedLM



def load_model(model_name, model_ckpt, text_encoder, config=None, device=None):
    tokenizer = BertTokenizer.from_pretrained(text_encoder, clean_up_tokenization_spaces=True)
    ref_model = BertForMaskedLM.from_pretrained(text_encoder)    
    try:
        if model_name in ['ALBEF', 'TCL']:
            model = ALBEF(config=config, text_encoder=text_encoder, tokenizer=tokenizer)
            checkpoint = torch.load(model_ckpt, map_location='cpu')
        else:
            model, preprocess = clip.load(model_ckpt, device=device)
            model.set_tokenizer(tokenizer)
            return model, ref_model, tokenizer
    except:
        print("load_model 出错")
        print("模型名称为：",model_name)
        print(model_ckpt)
        print(text_encoder)
        raise
    
    try:
        state_dict = checkpoint['model']
    except:
        state_dict = checkpoint

    if model_name == 'TCL':
        pos_embed_reshaped = interpolate_pos_embed(state_dict['visual_encoder.pos_embed'],model.visual_encoder)         
        state_dict['visual_encoder.pos_embed'] = pos_embed_reshaped
        m_pos_embed_reshaped = interpolate_pos_embed(state_dict['visual_encoder_m.pos_embed'],model.visual_encoder_m)   
        state_dict['visual_encoder_m.pos_embed'] = m_pos_embed_reshaped 

    for key in list(state_dict.keys()):
        if 'bert' in key:
            encoder_key = key.replace('bert.', '')
            state_dict[encoder_key] = state_dict[key]
            del state_dict[key]
    model.load_state_dict(state_dict, strict=False)
    
    return model, ref_model, tokenizer


