"""관절 각도로 팔의 위치 계산하기 (움직이기 전에 지나갈 길을 검사하는 용도)"""
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# 손목 카메라가 TCP의 어디에 달려 있는지. 팀 파일(T_gripper2camera.npy)은 약 50 mm 어긋나서, 스캔 사진으로 다듬은 값을 씀
HAND_EYE = np.load(Path(__file__).resolve().parent / "T_tcp_camera_refined.npy")
TCP = 212.6                     # 손목 끝에서 등록된 TCP까지 (mm). 저장한 자세 6개로 계산한 값


def step(axis="z", angle=0.0, move=(0, 0, 0)):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler(axis, angle, degrees=True).as_matrix()
    matrix[:3, 3] = move
    return matrix


def hand(joints):
    """손목 끝의 위치와 방향 (4x4)"""
    q = joints
    return (step("z", q[0], (0, 0, 135)) @ step("y", q[1], (0, 6.2, 0)) @ step("y", q[2], (0, 0, 411))
            @ step("z", q[3], (0, 0, 368)) @ step("y", q[4]) @ step("z", q[5], (0, 0, 121)))


def tool(joints):
    """TCP의 위치와 방향 (4x4)"""
    return hand(joints) @ step(move=(0, 0, TCP))


def hand_points(joints):
    """그리퍼와 카메라를 대표하는 점들 (로봇 기준 mm). 앞 2개는 손가락 끝"""
    spots = [(-50, 0, 250), (50, 0, 250), (0, 0, 250), (-70, 0, 120), (70, 0, 120), (0, 0, 60),
             (-15, 110, -10), (80, 110, -10), (33, 76, 5), (0, -60, 0),
             (-15, 82, 34), (80, 82, 34)]          # 마지막 2개는 카메라 앞면의 양 끝
    return (hand(joints) @ np.c_[spots, np.ones(len(spots))].T).T[:, :3]


def path_points(start, goal, count=25):
    """movej로 가는 동안 지나갈 점들"""
    start, goal = np.array(start), np.array(goal)
    return np.array([hand_points(start + (goal - start) * t) for t in np.linspace(0, 1, count)])


def pose_matrix(pose):
    """로봇이 알려준 좌표(posx)를 4x4로"""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("ZYZ", pose[3:6], degrees=True).as_matrix()
    matrix[:3, 3] = pose[:3]
    return matrix
