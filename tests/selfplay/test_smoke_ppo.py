"""Analytic same-player terminal GAE, censor exclusion and a learnable toy task."""
import copy
import numpy as np
import pytest
import torch
from src.doubles.selfplay.smoke_ppo import gae,prepare_game
from src.doubles.selfplay.smoke_model import conditional_log_prob


@pytest.mark.parametrize('sign',[1,-1,0])
def test_gamma1_lambda1_is_same_player_terminal_return(sign):
    advantage,target=gae([0,0,sign],[.2,-.3,.6],[False,False,True],1,1)
    assert np.allclose(target,[sign]*3)
    assert np.allclose(advantage,np.array([sign]*3)-[.2,-.3,.6])


def test_gae_matches_hand_computed_own_decision_clock():
    a,r=gae([0,1],[.2,.4],[False,True],1,.95)
    assert np.allclose(a,[.77,.6]) and np.allclose(r,[.97,1.])
    # A wait adds no sample or sign inversion; preview is an ordinary decision.
    assert a[0]>0 and a[1]>0


@pytest.mark.parametrize('terminal',[[False,False],[True,True]])
def test_gae_refuses_unfinished_or_concatenated_games(terminal):
    with pytest.raises(ValueError):gae([0,1],[0,0],terminal)


def test_censored_game_is_rejected_before_any_training_sample():
    with pytest.raises(ValueError,match='Incomplete'):
        prepare_game({'complete':False,'terminated':False,'truncated':True},{},'v')


def test_conditional_policy_learns_fixed_opponent_coordination_task():
    # Terminal bandit: pair(1,1) wins, other legal pairs lose. Uniform behavior
    # visits all4 pairs. Predeclared target >.8 after80 small clipped updates.
    torch.manual_seed(4)
    first=torch.nn.Parameter(torch.zeros(1,2));pair=torch.nn.Parameter(torch.zeros(1,4))
    pairs=torch.tensor([[[0,0],[0,1],[1,0],[1,1]]]);valid=torch.ones(1,4,dtype=torch.bool)
    optimizer=torch.optim.Adam([first,pair],lr=.08);reward=torch.tensor([-1.,-1.,-1.,1.])
    initial=float(conditional_log_prob(first,pair,pairs,valid).exp()[0,3].detach())
    for _ in range(80):
        old=conditional_log_prob(first,pair,pairs,valid).detach()
        p=old.exp()[0];adv=reward-(p*reward).sum()
        lp=conditional_log_prob(first,pair,pairs,valid);ratio=(lp-old).exp()[0]
        loss=-(p*torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)).sum()
        optimizer.zero_grad();loss.backward();assert torch.isfinite(first.grad).all();optimizer.step()
    final=float(conditional_log_prob(first,pair,pairs,valid).exp()[0,3].detach())
    assert initial==.25 and final>.8
