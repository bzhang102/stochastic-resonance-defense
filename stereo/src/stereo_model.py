# Modified in 2026 from Stereopagnosia (github.com/alexklwong/stereopagnosia) for
# "Test-Time Defense Against Adversarial Attacks via Stochastic Resonance of Latent Ensembles (NeurIPS 2026)": added set_defense (stochastic resonance, randomized and latent smoothing), applied in forward and compute_loss.
'''
Authors: Alex Wong <alexw@cs.ucla.edu>, Mukund Mundhra <mukundmundhra@cs.ucla.edu>

If this code is useful to you, please consider citing the following paper:

A. Wong, M. Mundhra, and S. Soatto. Stereopagnosia: Fooling Stereo Networks with Adversarial Perturbations.
https://arxiv.org/pdf/2009.10142.pdf

@inproceedings{wong2021stereopagnosia,
  title={Stereopagnosia: Fooling Stereo Networks with Adversarial Perturbations},
  author={Wong, Alex and Mundhra, Mukund and Soatto, Stefano},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={35},
  year={2021}
}
'''
import torch
import global_constants as settings
from stochastic_resonance import \
    StochasticResonance, LatentNoise, install_feature_wrapper, remove_feature_wrapper, \
    DEFENSE_METHOD_AVAILABLE


class StereoModel(object):
    '''
    Wrapper class for all stereo models

    Args:
        method : str
            stereo model to use
        device : torch.device
            device to run optimization
    '''

    def __init__(self,
                 method,
                 device=torch.device(settings.CUDA)):

        self.method = method

        if method == 'psmnet':
            from psmnet_model import PSMNetModel
            self.model = PSMNetModel(device=device)
        elif method == 'deeppruner':
            from deeppruner_model import DeepPrunerModel
            self.model = DeepPrunerModel(device=device)
        elif method == 'aanet':
            from aanet_model import AANetModel
            self.model = AANetModel(device=device)

        self.defense_method = 'none'
        self.n_sample_smoothing = settings.N_SAMPLE_SMOOTHING
        self.sigma_smoothing = settings.SIGMA_SMOOTHING

    def set_defense(self,
                    defense_method='none',
                    sr_d_x=settings.SR_D_X,
                    sr_d_y=settings.SR_D_Y,
                    sr_chunk_size=settings.SR_CHUNK_SIZE,
                    sr_boundary=settings.SR_BOUNDARY,
                    n_sample_smoothing=settings.N_SAMPLE_SMOOTHING,
                    sigma_smoothing=settings.SIGMA_SMOOTHING):
        '''
        Configures a test-time defense; call after restore_model

        Args:
            defense_method : str
                none, stochastic_resonance, randomized_smoothing, latent_smoothing
            sr_d_x : int
                stochastic resonance: maximum horizontal translation in pixels
            sr_d_y : int
                stochastic resonance: maximum vertical translation in pixels
            sr_chunk_size : int
                stochastic resonance: translations per encoder forward pass (0 for all)
            sr_boundary : str
                stochastic resonance: zero or valid
            n_sample_smoothing : int
                smoothing baselines: number of noise samples to average over
            sigma_smoothing : float
                randomized smoothing: std of noise in [0, 1] image space;
                latent smoothing: std of noise relative to per-channel feature std
        '''

        assert defense_method in DEFENSE_METHOD_AVAILABLE, \
            'Invalid defense method: {}, available: {}'.format(defense_method, DEFENSE_METHOD_AVAILABLE)

        network = self.model.model

        # Remove any previously installed feature wrapper
        remove_feature_wrapper(network)

        self.defense_method = defense_method
        self.n_sample_smoothing = n_sample_smoothing
        self.sigma_smoothing = sigma_smoothing

        if defense_method == 'stochastic_resonance':
            install_feature_wrapper(
                network,
                lambda encoder: StochasticResonance(
                    encoder,
                    d_x=sr_d_x,
                    d_y=sr_d_y,
                    chunk_size=sr_chunk_size,
                    boundary=sr_boundary))

        elif defense_method == 'latent_smoothing':
            install_feature_wrapper(
                network,
                lambda encoder: LatentNoise(encoder, sigma=sigma_smoothing))

    def __smoothed(self, func, image0, image1):
        '''
        Averages func over Gaussian samples for the smoothing baselines
        '''

        outputs = None

        for _ in range(self.n_sample_smoothing):

            if self.defense_method == 'randomized_smoothing':
                image0_noisy = image0 + self.sigma_smoothing * torch.randn_like(image0)
                image1_noisy = image1 + self.sigma_smoothing * torch.randn_like(image1)
            else:
                # Latent smoothing injects noise inside the network
                image0_noisy, image1_noisy = image0, image1

            output = func(image0_noisy, image1_noisy)
            outputs = output if outputs is None else outputs + output

        return outputs / float(self.n_sample_smoothing)

    def forward(self, image0, image1=None):
        '''
        Forwards stereo pair through network

        Args:
            image0 : tensor
                N x C x H x W left image
            image1 : tensor
                N x C x H x W right image

        Returns:
            tensor : N x 1 x H x W disparity
        '''
        if image1 is None:
            image0, image1 = image0

        if self.defense_method in ['randomized_smoothing', 'latent_smoothing']:
            return self.__smoothed(self.model.forward, image0, image1)

        outputs = self.model.forward(image0, image1)

        return outputs

    def compute_loss(self, image0, image1, ground_truth):
        '''
        Computes training loss

        Args:
            image0 : tensor
                N x C x H x W left image
            image1 : tensor
                N x C x H x W right image
            ground_truth : tensor
                N x 1 x H x W disparity

        Returns:
            float : loss
        '''

        if self.defense_method in ['randomized_smoothing', 'latent_smoothing']:
            # Expectation over transformation for attacks that are aware of the defense
            return self.__smoothed(
                lambda i0, i1: self.model.compute_loss(i0, i1, ground_truth), image0, image1)

        return self.model.compute_loss(image0, image1, ground_truth)

    def parameters(self):
        '''
        Returns the list of parameters in the model

        Returns:
            list : list of parameters
        '''

        return self.model.parameters()

    def named_parameters(self):
        '''
        Returns the list of named parameters in the model

        Returns:
            list : list of parameters
        '''

        return self.model.named_parameters()

    def train(self):
        '''
        Sets model to training mode
        '''

        return self.model.train()

    def eval(self):
        '''
        Sets model to evaluation mode
        '''

        return self.model.eval()

    def save_model(self, save_path):
        '''
        Stores weights into a checkpoint
        Args:
            save_path : str
                path to model weights
        '''

        self.model.save_model(save_path)

    def restore_model(self, restore_path):
        '''
        Loads weights from checkpoint
        Args:
            restore_path : str
                path to model weights
        '''

        self.model.restore_model(restore_path)
