import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from random import betavariate
import sys
sys.path.append('..')
import functools
import matplotlib.pyplot as plt
import torch
import numpy as np
import abc
from models.utils import from_flattened_numpy, to_flattened_numpy, get_score_fn
from scipy import integrate
import sde_lib
from models import utils as mutils
from skimage.metrics import peak_signal_noise_ratio as compare_psnr,structural_similarity as compare_ssim,mean_squared_error as compare_mse
#import odl
import glob
#import pydicom
from cv2 import imwrite,resize
#from func_test import WriteInfo
from scipy.io import loadmat,savemat


import torch.nn as nn
import torch.optim as optim
import skimage
from skimage import img_as_ubyte
import cv2

'''
from radon_utils import (create_sinogram,bp,filter_op,
                        fbp,reade_ima,write_img,sinogram_2c_to_img,
                        padding_img,unpadding_img,indicate)
'''
from time import sleep                        
import scipy.io as scio
#import odl

'''
Fan_angle_partition = odl.uniform_partition(0, 2 * np.pi, 720)
Fan_detector_partition = odl.uniform_partition(-180, 180, 720)
# Fan_geometry = odl.tomo.FanBeamGeometry(Fan_angle_partition, Fan_detector_partition,
#                             src_radius=500, det_radius=500)
Fan_geometry = odl.tomo.Parallel2dGeometry(Fan_angle_partition, Fan_detector_partition)
Fan_reco_space = odl.uniform_discr(min_pt=[-128, -128], max_pt=[128, 128], shape=[512, 512], dtype='float32')
Fan_ray_trafo = odl.tomo.RayTransform(Fan_reco_space, Fan_geometry)
Fan_FBP = odl.tomo.fbp_op(Fan_ray_trafo)
Fan_filter = odl.tomo.fbp_filter_op(Fan_ray_trafo)
'''
_CORRECTORS = {}
_PREDICTORS = {}
fnumb = '3_10_5'


# 加载权重数组
mat_weight_data = scio.loadmat('weight2.mat')['weight']
weight_array = cv2.resize(mat_weight_data, (256, 256))
weight_array = torch.from_numpy(weight_array)
weight_array = weight_array.to(torch.float32).to('cuda')

# 加载mask数组
# random_mask = scio.loadmat(f'mask/random_mask_{fnumb}.mat')['mask']
# # random_mask = scio.loadmat(f'/home/b110/code1/xzz/ncsn_test/ncsnpp_ct_small_versioin2/random2D_R4.mat')['mask']
# random_mask = torch.from_numpy(random_mask)
# random_mask = random_mask.to(torch.float32).to('cuda')

def set_predict(num):
  if num == 0:
    return 'None'
  elif num == 1:
    return 'EulerMaruyamaPredictor'
  elif num == 2:
    return 'ReverseDiffusionPredictor'

def set_correct(num):
  if num == 0:
    return 'None'
  elif num == 1:
    return 'LangevinCorrector'
  elif num == 2:
    return 'AnnealedLangevinDynamics'

def padding_img(img):
    b,w,h = img.shape
    h1 = 768
    tmp = np.zeros([b,h1,h1])
    x_start = int((h1 -w)//2)
    y_start = int((h1 -h)//2)
    tmp[:,x_start:x_start+w,y_start:y_start+h] = img
    return tmp

def unpadding_img(img):
    b,w,h = img.shape[0],720,720
    h1 = 768
    tmp = np.zeros([b,h1,h1])
    x_start = int((h1 -w)//2)
    y_start = int((h1 -h)//2)
    return img[:,x_start:x_start+w,y_start:y_start+h]

def init_ct_op(img,r):
  batch = img.shape[0]
  sinogram = np.zeros([batch,720,720])
  # 保存东西用的，占显存多，assert false一下
  # ttt = [4,6,8,12,14,16,18,10]
  # wt = [0,2,4,6,8,10]
  #
  # t_sinogram = Fan_ray_trafo(img[2,...]).data
  # for u in ttt:
  #   mask = np.zeros([720,720])
  #   tu = np.zeros([720,720])
  #   mask[::u,:] = 1
  #   for w in wt:
  #     if w >= u:
  #       continue
  #     ind = np.arange(0,720,u)
  #     for ii in range(w):
  #       # ind += ii
  #       ind_n = ind + ii
  #       ind_n = np.clip(ind_n,0,719)
  #
  #       mask[ind_n,:] = 1
  #     tu = t_sinogram * mask
  #     savemat('./sparse_sinogram_img/R_{}_W_{}.mat'.format(u,w),{"Img":tu})
  #     write_img(tu,'./sparse_sinogram_img/R_{}_W_{}.png'.format(u,w))

  sparse_sinogram = np.zeros([batch,720,720])
  ori_img = np.zeros_like(img)
  sinogram_max = np.zeros([batch,1])
  for i in range(batch):
    sinogram[i,...] = Fan_ray_trafo(img[i,...]).data
    ori_img[i,...] = Fan_FBP(sinogram[i,...]).data
    sinogram_max[i,0] = sinogram[i,...].max()
    # sinogram[i,...] /= sinogram_max[i,0]
    t = np.copy(sinogram[i,::r,:])
    sparse_sinogram[i,...] = resize(t,[720,720])
  
  return ori_img, sparse_sinogram.astype(np.float32), sinogram.astype(np.float32),sinogram_max


def register_predictor(cls=None, *, name=None):
  """A decorator for registering predictor classes."""

  def _register(cls):
    if name is None:
      local_name = cls.__name__
    else:
      local_name = name
    if local_name in _PREDICTORS:
      raise ValueError(f'Already registered model with name: {local_name}')
    _PREDICTORS[local_name] = cls
    return cls

  if cls is None:
    return _register
  else:
    return _register(cls)


def register_corrector(cls=None, *, name=None):
  """A decorator for registering corrector classes."""

  def _register(cls):
    if name is None:
      local_name = cls.__name__
    else:
      local_name = name
    if local_name in _CORRECTORS:
      raise ValueError(f'Already registered model with name: {local_name}')
    _CORRECTORS[local_name] = cls
    return cls

  if cls is None:
    return _register
  else:
    return _register(cls)


def get_predictor(name):
  return _PREDICTORS[name]


def get_corrector(name):
  return _CORRECTORS[name]


def get_sampling_fn(config, sde, shape, inverse_scaler, eps):
  """Create a sampling function.

  Args:
    config: A `ml_collections.ConfigDict` object that contains all configuration information.
    sde: A `sde_lib.SDE` object that represents the forward SDE.
    shape: A sequence of integers representing the expected shape of a single sample.
    inverse_scaler: The inverse data normalizer function.
    eps: A `float` number. The reverse-time SDE is only integrated to `eps` for numerical stability.

  Returns:
    A function that takes random states and a replicated training state and outputs samples with the
      trailing dimensions matching `shape`.
  """

  sampler_name = config.sampling.method # pc
  # Probability flow ODE sampling with black-box ODE solvers
  if sampler_name.lower() == 'ode':
    sampling_fn = get_ode_sampler(sde=sde,
                                  shape=shape,
                                  inverse_scaler=inverse_scaler,
                                  denoise=config.sampling.noise_removal,
                                  eps=eps,
                                  device=config.device)
  # Predictor-Corrector sampling. Predictor-only and Corrector-only samplers are special cases.
  elif sampler_name.lower() == 'pc':
    predictor = get_predictor(config.sampling.predictor.lower())
    corrector = get_corrector(config.sampling.corrector.lower())
    sampling_fn = get_pc_sampler(sde=sde,
                                 shape=shape,
                                 predictor=predictor,
                                 corrector=corrector,
                                 inverse_scaler=inverse_scaler,
                                 snr=config.sampling.snr,
                                 n_steps=config.sampling.n_steps_each,
                                 probability_flow=config.sampling.probability_flow,
                                 continuous=config.training.continuous,
                                 denoise=config.sampling.noise_removal,
                                 eps=eps,
                                 device=config.device)
  else:
    raise ValueError(f"Sampler name {sampler_name} unknown.")

  return sampling_fn


class Predictor(abc.ABC):
  """The abstract class for a predictor algorithm."""

  def __init__(self, sde, score_fn, probability_flow=False):
    super().__init__()
    self.sde = sde
    # Compute the reverse SDE/ODE
    self.rsde = sde.reverse(score_fn, probability_flow)
    self.score_fn = score_fn

  @abc.abstractmethod
  def update_fn(self, x, t):
    """One update of the predictor.

    Args:
      x: A PyTorch tensor representing the current state
      t: A Pytorch tensor representing the current time step.

    Returns:
      x: A PyTorch tensor of the next state.
      x_mean: A PyTorch tensor. The next state without random noise. Useful for denoising.
    """
    pass


class Corrector(abc.ABC):
  """The abstract class for a corrector algorithm."""

  def __init__(self, sde, score_fn, snr, n_steps):
    super().__init__()
    self.sde = sde
    self.score_fn = score_fn
    self.snr = snr
    self.n_steps = n_steps

  @abc.abstractmethod
  def update_fn(self, x, t):
    """One update of the corrector.

    Args:
      x: A PyTorch tensor representing the current state
      t: A PyTorch tensor representing the current time step.

    Returns:
      x: A PyTorch tensor of the next state.
      x_mean: A PyTorch tensor. The next state without random noise. Useful for denoising.
    """
    pass


@register_predictor(name='euler_maruyama')
class EulerMaruyamaPredictor(Predictor):
  def __init__(self, sde, score_fn, probability_flow=False):
    super().__init__(sde, score_fn, probability_flow)

  def update_fn(self, x, t):
    dt = -1. / self.rsde.N
    z = torch.randn_like(x)
    drift, diffusion = self.rsde.sde(x, t)
    x_mean = x + drift * dt
    x = x_mean + diffusion[:, None, None, None] * np.sqrt(-dt) * z
    return x, x_mean

#===================================================================== ReverseDiffusionPredictor 
@register_predictor(name='reverse_diffusion')
class ReverseDiffusionPredictor(Predictor):
  def __init__(self, sde, score_fn, probability_flow=False):
    super().__init__(sde, score_fn, probability_flow)

  def update_fn(self, x, t):
    f, G = self.rsde.discretize(x, t)
    z = torch.randn_like(x)
    x_mean = x - f
    x = x_mean + G[:, None, None, None] * z
    return x, x_mean
#=====================================================================

@register_predictor(name='ancestral_sampling')
class AncestralSamplingPredictor(Predictor):
  """The ancestral sampling predictor. Currently only supports VE/VP SDEs."""

  def __init__(self, sde, score_fn, probability_flow=False):
    super().__init__(sde, score_fn, probability_flow)
    if not isinstance(sde, sde_lib.VPSDE) and not isinstance(sde, sde_lib.VESDE):
      raise NotImplementedError(f"SDE class {sde.__class__.__name__} not yet supported.")
    assert not probability_flow, "Probability flow not supported by ancestral sampling"

  def vesde_update_fn(self, x, t):
    sde = self.sde
    timestep = (t * (sde.N - 1) / sde.T).long()
    sigma = sde.discrete_sigmas[timestep]
    adjacent_sigma = torch.where(timestep == 0, torch.zeros_like(t), sde.discrete_sigmas.to(t.device)[timestep - 1])
    score = self.score_fn(x, t)
    x_mean = x + score * (sigma ** 2 - adjacent_sigma ** 2)[:, None, None, None]
    std = torch.sqrt((adjacent_sigma ** 2 * (sigma ** 2 - adjacent_sigma ** 2)) / (sigma ** 2))
    noise = torch.randn_like(x)
    x = x_mean + std[:, None, None, None] * noise
    return x, x_mean

  def vpsde_update_fn(self, x, t):
    sde = self.sde
    timestep = (t * (sde.N - 1) / sde.T).long()
    beta = sde.discrete_betas.to(t.device)[timestep]
    score = self.score_fn(x, t)
    x_mean = (x + beta[:, None, None, None] * score) / torch.sqrt(1. - beta)[:, None, None, None]
    noise = torch.randn_like(x)
    x = x_mean + torch.sqrt(beta)[:, None, None, None] * noise
    return x, x_mean

  def update_fn(self, x, t):
    if isinstance(self.sde, sde_lib.VESDE):
      return self.vesde_update_fn(x, t)
    elif isinstance(self.sde, sde_lib.VPSDE):
      return self.vpsde_update_fn(x, t)


@register_predictor(name='none')
class NonePredictor(Predictor):
  """An empty predictor that does nothing."""

  def __init__(self, sde, score_fn, probability_flow=False):
    pass

  def update_fn(self, x, t):
    return x, x

#================================================================================================== LangevinCorrector
@register_corrector(name='langevin')
class LangevinCorrector(Corrector):
  def __init__(self, sde, score_fn, snr, n_steps):
    super().__init__(sde, score_fn, snr, n_steps)
    if not isinstance(sde, sde_lib.VPSDE) \
        and not isinstance(sde, sde_lib.VESDE) \
        and not isinstance(sde, sde_lib.subVPSDE):
      raise NotImplementedError(f"SDE class {sde.__class__.__name__} not yet supported.")

  def update_fn(self, x, t):
    sde = self.sde
    score_fn = self.score_fn
    n_steps = self.n_steps
    target_snr = self.snr
    if isinstance(sde, sde_lib.VPSDE) or isinstance(sde, sde_lib.subVPSDE):
      timestep = (t * (sde.N - 1) / sde.T).long()
      alpha = sde.alphas.to(t.device)[timestep]
    else:
      alpha = torch.ones_like(t)

    for i in range(n_steps):
      grad = score_fn(x, t)
      noise = torch.randn_like(x)
      grad_norm = torch.norm(grad.reshape(grad.shape[0], -1), dim=-1).mean()
      noise_norm = torch.norm(noise.reshape(noise.shape[0], -1), dim=-1).mean()
      step_size = (target_snr * noise_norm / grad_norm) ** 2 * 2 * alpha
      x_mean = x + step_size[:, None, None, None] * grad
      x = x_mean + torch.sqrt(step_size * 2)[:, None, None, None] * noise

    return x, x_mean
#==================================================================================================

@register_corrector(name='ald')
class AnnealedLangevinDynamics(Corrector):
  """The original annealed Langevin dynamics predictor in NCSN/NCSNv2.

  We include this corrector only for completeness. It was not directly used in our paper.
  """

  def __init__(self, sde, score_fn, snr, n_steps):
    super().__init__(sde, score_fn, snr, n_steps)
    if not isinstance(sde, sde_lib.VPSDE) \
        and not isinstance(sde, sde_lib.VESDE) \
        and not isinstance(sde, sde_lib.subVPSDE):
      raise NotImplementedError(f"SDE class {sde.__class__.__name__} not yet supported.")

  def update_fn(self, x, t):
    sde = self.sde
    score_fn = self.score_fn
    n_steps = self.n_steps
    target_snr = self.snr
    if isinstance(sde, sde_lib.VPSDE) or isinstance(sde, sde_lib.subVPSDE):
      timestep = (t * (sde.N - 1) / sde.T).long()
      alpha = sde.alphas.to(t.device)[timestep]
    else:
      alpha = torch.ones_like(t)

    std = self.sde.marginal_prob(x, t)[1]

    for i in range(n_steps):
      grad = score_fn(x, t)
      noise = torch.randn_like(x)
      step_size = (target_snr * std) ** 2 * 2 * alpha
      x_mean = x + step_size[:, None, None, None] * grad
      x = x_mean + noise * torch.sqrt(step_size * 2)[:, None, None, None]

    return x, x_mean


@register_corrector(name='none')
class NoneCorrector(Corrector):
  """An empty corrector that does nothing."""

  def __init__(self, sde, score_fn, snr, n_steps):
    pass

  def update_fn(self, x, t):
    return x, x

#========================================================================================================

def shared_predictor_update_fn(x, t, sde, model, predictor, probability_flow, continuous):
  """A wrapper that configures and returns the update function of predictors."""
  score_fn = mutils.get_score_fn(sde, model, train=False, continuous=continuous)
  if predictor is None:
    # Corrector-only sampler
    predictor_obj = NonePredictor(sde, score_fn, probability_flow)
  else:
    predictor_obj = predictor(sde, score_fn, probability_flow)
  return predictor_obj.update_fn(x, t)


def shared_corrector_update_fn(x, t, sde, model, corrector, continuous, snr, n_steps):
  """A wrapper tha configures and returns the update function of correctors."""
  score_fn = mutils.get_score_fn(sde, model, train=False, continuous=continuous)
  if corrector is None:
    # Predictor-only sampler
    corrector_obj = NoneCorrector(sde, score_fn, snr, n_steps)
  else:
    corrector_obj = corrector(sde, score_fn, snr, n_steps)
  return corrector_obj.update_fn(x, t)

#========================================================================================================
# def samples(img,device):
#     value = torch.zeros(7564,dtype=torch.float64,device=device)
#     for i in range(7564):
#         fp = sio.loadmat("/home/liuqg/LX/base_image_128X128/" + str(i+1) + ".mat")
#         p = fp['p1']
#         p = np.float64(p)
#         p = torch.from_numpy(p).to(device)
#         p2 = p*img
#         I = torch.sum(p2)
#         value[i] = I
#         # print(i)
#     I1 = value[0:7564:4]               
#     I2 = value[1:7564:4]
#     I3 = value[2:7564:4]
#     I4 = value[3:7564:4]

#     f_value_r = I1-I3
#     f_value_i = I2-I4
#     f_value = torch.stack([f_value_r,f_value_i],dim=0)
#     f_value = f_value[:,30:]
#     f_value2 = torch.flip(f_value[:,1:],dims=[1])
#     f_value2[1] = -f_value2[1]
#     f_value = torch.cat([f_value2,f_value],dim=1)
#     image_k = torch.reshape(f_value,[2,61,61])
#     image_k = image_k.permute(1,2,0)
#     image_k = torch.unsqueeze(image_k,0)
    
#     image = torch.irfft(image_k,signal_ndim=2,signal_sizes=(61,61),onesided=False)
#     image = torch.abs(image)
#     image=image/torch.max(image.detach())
    
#     return image
def samples(img,device):
    value = torch.zeros(7564,dtype=torch.float64,device=device)
    for i in range(7564):
        #fp = sio.loadmat("/home/liuqg/LX/base_image_128X128/" + str(i+1) + ".mat")
        fp = scio.loadmat("/home/lqg/LX/real_construction_data/z6.jpg")
        p = fp['p1']
        p = np.float64(p)
        p = torch.from_numpy(p).to(device)
        p2 = p*img
        I = torch.sum(p2)
        value[i] = I
        # print(i)
    I1 = value[0:7564:4]               
    I2 = value[1:7564:4]
    I3 = value[2:7564:4]
    I4 = value[3:7564:4]
    f_value = torch.complex((I1-I3),(I2-I4))
    f_value = f_value[30:]
    f_value2 = torch.conj(torch.flip(f_value[1:],dims=(0,)))
    f_value_all = torch.cat((f_value2,f_value))
    image_k = f_value_all.reshape([61,61])
    image_k = torch.fft.ifftshift(image_k)
    image = torch.fft.ifft2(image_k)
    image = torch.abs(image)
    image=image/torch.max(image.detach())
    return image

def get_pc_sampler(sde, sde2, predictor, corrector, inverse_scaler, snr,
                   n_steps=1, probability_flow=False, continuous=False, continuous2=False,
                   denoise=True, eps=1e-3, device='cuda', device2='cuda'):
  """Create a Predictor-Corrector (PC) sampler.

  Args:
    sde: An `sde_lib.SDE` object representing the forward SDE.
    shape: A sequence of integers. The expected shape of a single sample.
    predictor: A subclass of `sampling.Predictor` representing the predictor algorithm.
    corrector: A subclass of `sampling.Corrector` representing the corrector algorithm.
    inverse_scaler: The inverse data normalizer.
    snr: A `float` number. The signal-to-noise ratio for configuring correctors.
    n_steps: An integer. The number of corrector steps per predictor update.
    probability_flow: If `True`, solve the reverse-time probability flow ODE when running the predictor.
    continuous: `True` indicates that the score model was continuously trained.
    denoise: If `True`, a/code/22hat returns samples and the number of function evaluations during sampling.
  """
  # Create predictor & corrector update functions
  predictor_update_fn_img = functools.partial(shared_predictor_update_fn,
                                          sde=sde,
                                          predictor=predictor,
                                          probability_flow=probability_flow,
                                          continuous=continuous)
  corrector_update_fn_img = functools.partial(shared_corrector_update_fn,
                                          sde=sde,
                                          corrector=corrector,
                                          continuous=continuous,
                                          snr=snr,
                                          n_steps=n_steps)
  
  predictor_update_fn_freq = functools.partial(shared_predictor_update_fn,
                                          sde=sde2,
                                          predictor=predictor,
                                          probability_flow=probability_flow,
                                          continuous=continuous2)
  corrector_update_fn_freq = functools.partial(shared_corrector_update_fn,
                                          sde=sde2,
                                          corrector=corrector,
                                          continuous=continuous2,
                                          snr=snr,
                                          n_steps=n_steps)

  def pc_sampler(model, model2, check_num, predict, correct):
    
    def squeeze_fft(x_mean):
      ## [1, 1, 256, 256] --> [256, 256]
      x_mean = torch.squeeze(x_mean,0)
      x_mean = torch.squeeze(x_mean,0)
      x_mean_k = torch.fft.fft2(x_mean)
      x_mean_k = torch.fft.fftshift(x_mean_k)
      return x_mean_k
    
    def ifft_unsqueeze(x_mean_k):
      ## [256, 256] --> [1, 1, 256, 256]
      x_mean_k = torch.fft.ifftshift(x_mean_k)
      x_mean = torch.fft.ifft2(x_mean_k)
      x_mean = torch.abs(x_mean)
      x_mean = x_mean / torch.max(x_mean)
      x_mean = torch.unsqueeze(x_mean,0)
      x_mean = torch.unsqueeze(x_mean,0)
      return x_mean
    
    def freq_normalize_stack(x_mean_k):
      ## [256, 256] --> [1, 2, 256, 256]
      x_mean_real, x_mean_img = np.real(x_mean_k), np.imag(x_mean_k)
      # normalize
      x_mean_real_min, x_mean_real_max = x_mean_real.min(), x_mean_real.max()
      x_mean_img_min, x_mean_img_max = x_mean_img.min(), x_mean_img.max()
      x_mean_real = 2 * (x_mean_real - x_mean_real_min) / (x_mean_real_max - x_mean_real_min) - 1
      x_mean_img = 2 * (x_mean_img - x_mean_img_min) / (x_mean_img_max - x_mean_img_min) - 1
      x_mean_k = torch.stack([x_mean_real, x_mean_img], dim=0)
      x_mean_k = torch.unsqueeze(x_mean_k,0)
      return x_mean_k

    def dc(x_mean_k, y_k):
      # 659   698
      # if i % 10 != 0: return
      # if i % 4 != 0: return
      # x_mean_k = x_mean_k * (1.0-random_mask) + y_k * random_mask
      # 5%
      if flag == 5:
        if y_k_centerX < 28:
          x_mean_k[img_center-y_k_centerX:img_center+y_k_centerX,img_center-y_k_centerY:img_center+y_k_centerY] = y_k
        else:
          if img_size == 128:
            x_mean_k[img_center-14:img_center+14,img_center-14:img_center+14] = y_k[y_k_centerX-14:y_k_centerX+14,y_k_centerY-14:y_k_centerY+14]
          else:
            x_mean_k[img_center-28:img_center+28,img_center-28:img_center+28] = y_k[y_k_centerX-28:y_k_centerX+28,y_k_centerY-28:y_k_centerY+28]
      # 3%
      elif flag == 3:
        if y_k_centerX < 22:
          x_mean_k[img_center-y_k_centerX:img_center+y_k_centerX,img_center-y_k_centerY:img_center+y_k_centerY] = y_k
        else:
          if img_size == 128:
            x_mean_k[img_center-11:img_center+11,img_center-11:img_center+11] = y_k[y_k_centerX-11:y_k_centerX+11,y_k_centerY-11:y_k_centerY+11]
          else:
            x_mean_k[img_center-22:img_center+22,img_center-22:img_center+22] = y_k[y_k_centerX-22:y_k_centerX+22,y_k_centerY-22:y_k_centerY+22]
      # 1%
      else:
        if y_k_centerX < 13:
          x_mean_k[img_center-y_k_centerX:img_center+y_k_centerX,img_center-y_k_centerY:img_center+y_k_centerY] = y_k
        else:
          if img_size == 128:
            x_mean_k[img_center-7:img_center+7,img_center-7:img_center+7] = y_k[y_k_centerX-7:y_k_centerX+7,y_k_centerY-7:y_k_centerY+7]
             
          else:
            x_mean_k[img_center-13:img_center+13,img_center-13:img_center+13] = y_k[y_k_centerX-13:y_k_centerX+13,y_k_centerY-13:y_k_centerY+13]
          # x_mean_k[128-11:128+11,128-11:128+11] = y_k[y_k_centerX-11:y_k_centerX+11,y_k_centerY-11:y_k_centerY+11]
          # x_mean_k[128-9:128+9,128-9:128+9] = y_k[y_k_centerX-9:y_k_centerX+9,y_k_centerY-9:y_k_centerY+9]
    
    x = 5
    wi = 0.5
    flag = 1 # sample rate (1, 3, 5)
    img_size = 256
    img_center = img_size // 2
    Mask = torch.ones(img_size, img_size)
    Mask[img_center-40:img_center+40,img_center-40:img_center+40] = 0
    # 导入图片
    # x_mean = torch.full([1,2,256,256],0.5,dtype=torch.float32)
    # 随机种子   22
    torch.manual_seed(0)
    x_mean_img = torch.rand([1,1,img_size,img_size],dtype=torch.float32)
    x_mean_img = x_mean_img.to(device).type(torch.cuda.FloatTensor)
    x_mean_freq = torch.rand([1,2,img_size,img_size],dtype=torch.float32)
    x_mean_freq = x_mean_freq.to(device).type(torch.cuda.FloatTensor)
    
   
    y_k = skimage.io.imread('/home/a604/code/xzz/data/8.12/10.59 .jpg', as_gray=True)
    y_k = y_k/np.max(y_k)
    y_k = np.fft.fftshift(np.fft.fft2(y_k))
    y_k = torch.from_numpy(y_k)
    y_k_img = y_k * 42
    y_k_freq = y_k * 42
    
    y_k_centerX = y_k.shape[0] // 2
    y_k_centerY = y_k.shape[1] // 2
    y_k = y_k.to(device)
    y_k_img = y_k_img.to(device)
    y_k_freq = y_k_freq.to(device)
    
    timesteps = torch.linspace(sde.T, eps, sde.N, device=device)
    timesteps2 = torch.linspace(sde2.T, eps, sde2.N, device=device2)
    
    for i in range(1000):
      t = timesteps[i]
      t2 = timesteps2[i]
      vec_t = torch.ones(x_mean_img.shape[0], device=t.device) * t
      vec_t2 = torch.ones(x_mean_freq.shape[0], device=t2.device) * t2
      
      ## 图像域
      x_mean_img_k = squeeze_fft(x_mean_img)
      dc(x_mean_img_k, y_k_img)
      x_mean_img = ifft_unsqueeze(x_mean_img_k)
      
      # P
      xx, x_mean_img = predictor_update_fn_img(x_mean_img, vec_t, model=model)
      x_mean_img = x_mean_img.detach()
      
        
      x_mean_img_k = squeeze_fft(x_mean_img)
      dc(x_mean_img_k, y_k_img)
      x_mean_img = ifft_unsqueeze(x_mean_img_k)
      
      # C
      xx, x_mean_img = corrector_update_fn_img(x_mean_img, vec_t, model=model)
      x_mean_img = x_mean_img.detach()
      
     
      ## 频域
      x_mean_freq = torch.squeeze(x_mean_freq,0)
      x_mean_freq = torch.complex(x_mean_freq[0], x_mean_freq[1])
      dc(x_mean_freq, y_k_freq)
      x_mean_freq = torch.mul(x_mean_freq, weight_array)
      # normalize
      # x_mean_freq = freq_normalize_stack(x_mean_freq)
      x_mean_real, x_mean_imag = np.real(x_mean_freq), np.imag(x_mean_freq)
      x_mean_freq = torch.stack([x_mean_real, x_mean_imag], dim=0) 
      x_mean_freq = torch.unsqueeze(x_mean_freq,0)
      # PC
      xx, x_mean_freq = predictor_update_fn_freq(x_mean_freq, vec_t2, model=model2)
      xx, x_mean_freq = corrector_update_fn_freq(x_mean_freq, vec_t2, model=model2)
      
      x_mean_freq = x_mean_freq.detach()
      x_mean_freq = torch.div(x_mean_freq, weight_array)
      x_mean_freq = torch.squeeze(x_mean_freq,0)
      x_mean_freq = torch.complex(x_mean_freq[0], x_mean_freq[1])

      ## 
      out_freq_k = x_mean_freq.cpu()
      out_freq = torch.fft.ifft2(torch.fft.ifftshift(out_freq_k))
      out_freq = torch.abs(out_freq) / torch.max(torch.abs(out_freq))
     
     
      out_img = x_mean_img.cpu()
      out_img = torch.squeeze(out_img,0)
      out_img = torch.squeeze(out_img,0)
      out_img = out_img / torch.max(torch.abs(out_img))
      
      out_img_k = torch.fft.fftshift(torch.fft.fft2(x_mean_img)
      out_k = out_img_k + out_freq_k* (1 - wi)
      out = torch.fft.ifft2(torch.fft.ifftshift(out_k))
      out_freq = torch.abs(out_k / torch.max(torch.abs(out_k))
      
      x_mean_img_k = squeeze_fft(x_mean_img)
      dc(x_mean_img_k, y_k_img)
      x_mean_img = ifft_unsqueeze(x_mean_img_k)
      x_mean_img = x_mean_img.to(device)
      dc(x_mean_freq, y_k_freq)
      x_mean_freq = torch.stack([torch.real(x_mean_freq), torch.imag(x_mean_freq)], dim=0) 
      x_mean_freq = torch.unsqueeze(x_mean_freq,0)
      x_mean_freq = x_mean_freq.to(device2)
      skimage.io.imsave(f"reconstruct/8.12/{i}.bmp", img_as_ubyte(out))
    #  skimage.io.imsave(f"reconstruct/temp/o1/{i}.bmp", img_as_ubyte(out))
      # skimage.io.imsave(f"reconstruct/ball/{flag}/{i}.bmp", img_as_ubyte(out))
      # skimage.io.imsave(f"reconstruct/cat_general/parallel/{flag}/{i}.bmp", img_as_ubyte(out))
      # skimage.io.imsave(f"reconstruct/badge/1/parallel/5_fnew/{i}.bmp", img_as_ubyte(out))
      # skimage.io.imsave(f"reconstruct/badge/1/parallel/{flag}/{i}.bmp", img_as_ubyte(out))
      # skimage.io.imsave(f"reconstruct/coin/simulate/1/obverse/{flag}/{i}.bmp", img_as_ubyte(out))
      # skimage.io.imsave(f"reconstruct/coin/practical/temp/{i}.bmp", img_as_ubyte(out))
      # skimage.io.imsave(f"reconstruct/coin/simulate/temp/{i}.bmp", img_as_ubyte(out))
      print(i)

  return pc_sampler

def get_ode_sampler(sde, shape, inverse_scaler,
                    denoise=False, rtol=1e-5, atol=1e-5,
                    method='RK45', eps=1e-3, device='cuda'):
  """Probability flow ODE sampler with the black-box ODE solver.

  Args:
    sde: An `sde_lib.SDE` object that represents the forward SDE.
    shape: A sequence of integers. The expected shape of a single sample.
    inverse_scaler: The inverse data normalizer.
    denoise: If `True`, add one-step denoising to final samples.
    rtol: A `float` number. The relative tolerance level of the ODE solver.
    atol: A `float` number. The absolute tolerance level of the ODE solver.
    method: A `str`. The algorithm used for the black-box ODE solver.
      See the documentation of `scipy.integrate.solve_ivp`.
    eps: A `float` number. The reverse-time SDE/ODE will be integrated to `eps` for numerical stability.
    device: PyTorch device.

  Returns:
    A sampling function that returns samples and the number of function evaluations during sampling.
  """

  def denoise_update_fn(model, x):
    score_fn = get_score_fn(sde, model, train=False, continuous=True)
    # Reverse diffusion predictor for denoising
    predictor_obj = ReverseDiffusionPredictor(sde, score_fn, probability_flow=False)
    vec_eps = torch.ones(x.shape[0], device=x.device) * eps
    _, x = predictor_obj.update_fn(x, vec_eps)
    return x

  def drift_fn(model, x, t):
    """Get the drift function of the reverse-time SDE."""
    score_fn = get_score_fn(sde, model, train=False, continuous=True)
    rsde = sde.reverse(score_fn, probability_flow=True)
    return rsde.sde(x, t)[0]

  def ode_sampler(model, z=None):
    """The probability flow ODE sampler with black-box ODE solver.

    Args:
      model: A score model.
      z: If present, generate samples from latent code `z`.
    Returns:
      samples, number of function evaluations.
    """
    with torch.no_grad():
      # Initial sample
      if z is None:
        # If not represent, sample the latent code from the prior distibution of the SDE.
        x = sde.prior_sampling(shape).to(device)
      else:
        x = z

      def ode_func(t, x):
        x = from_flattened_numpy(x, shape).to(device).type(torch.float32)
        vec_t = torch.ones(shape[0], device=x.device) * t
        drift = drift_fn(model, x, vec_t)
        return to_flattened_numpy(drift)

      # Black-box ODE solver for the probability flow ODE
      solution = integrate.solve_ivp(ode_func, (sde.T, eps), to_flattened_numpy(x),
                                    rtol=rtol, atol=atol, method=method)
      nfe = solution.nfev
      x = torch.tensor(solution.y[:, -1]).reshape(shape).to(device).type(torch.float32)

      # Denoising is equivalent to running one predictor step without adding noise
      if denoise:
        x = denoise_update_fn(model, x)

      x = inverse_scaler(x)
      return x, nfe

  return ode_sampler
