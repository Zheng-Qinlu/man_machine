import argparse
import cv2
import numpy as np
from torch import from_numpy, jit

from dataset_online import insert_data
# from image_online import upload_image_to_server
from modules.keypoints import extract_keypoints, group_keypoints
from modules.pose import Pose
from action_detect.detect import action_detect
from math import ceil, floor
class VideoReader(object):
    def __init__(self, file_name, code_name):
        self.file_name = file_name
        self.code_name = str(code_name)
        try:  # OpenCV needs int to read from webcam
            self.file_name = int(file_name)
        except ValueError:
            pass
    def __iter__(self):
        self.cap = cv2.VideoCapture(self.file_name)
        if not self.cap.isOpened():
            raise IOError('Video {} cannot be opened'.format(self.file_name))
        return self
    def __next__(self):
        was_read, img = self.cap.read()
        if not was_read:
            raise StopIteration
        cv2.putText(img, self.code_name, (5, 35),
                    cv2.FONT_HERSHEY_COMPLEX, 1, (0, 0, 255))
        return img
def normalize(img, img_mean, img_scale):
    img = np.array(img, dtype=np.float32)
    img = (img - img_mean) * img_scale
    return img
def pad_width(img, stride, pad_value, min_dims):
    h, w, _ = img.shape
    h = min(min_dims[0], h)
    min_dims[0] = ceil(min_dims[0] / float(stride)) * stride
    min_dims[1] = max(min_dims[1], w)
    min_dims[1] = ceil(min_dims[1] / float(stride)) * stride
    pad = []
    pad.append(int(floor((min_dims[0] - h) / 2.0)))
    pad.append(int(floor((min_dims[1] - w) / 2.0)))
    pad.append(int(min_dims[0] - h - pad[0]))
    pad.append(int(min_dims[1] - w - pad[1]))
    padded_img = cv2.copyMakeBorder(img, pad[0], pad[2], pad[1], pad[3],
                                    cv2.BORDER_CONSTANT, value=pad_value)
    return padded_img, pad
def infer_fast(net, img, net_input_height_size, stride, upsample_ratio, cpu,
               pad_value=(0, 0, 0), img_mean=(128, 128, 128), img_scale=1 / 256):
    height, width, _ = img.shape
    scale = net_input_height_size / height
    scaled_img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    scaled_img = normalize(scaled_img, img_mean, img_scale)
    min_dims = [net_input_height_size, max(scaled_img.shape[1], net_input_height_size)]
    padded_img, pad = pad_width(scaled_img, stride, pad_value, min_dims)
    tensor_img = from_numpy(padded_img).permute(2, 0, 1).unsqueeze(0).float()
    if not cpu:
        tensor_img = tensor_img.cuda()
    stages_output = net(tensor_img)
    stage2_heatmaps = stages_output[-2]
    heatmaps = np.transpose(stage2_heatmaps.squeeze().cpu().data.numpy(), (1, 2, 0))
    heatmaps = cv2.resize(heatmaps, (0, 0), fx=upsample_ratio, fy=upsample_ratio, interpolation=cv2.INTER_CUBIC)

    stage2_pafs = stages_output[-1]
    pafs = np.transpose(stage2_pafs.squeeze().cpu().data.numpy(), (1, 2, 0))
    pafs = cv2.resize(pafs, (0, 0), fx=upsample_ratio, fy=upsample_ratio, interpolation=cv2.INTER_CUBIC)

    return heatmaps, pafs, scale, pad
# def run_demo(net, action_net, images, height_size, cpu):
#     # net 提取关键点
#     # action_net 跌倒预测
#     net = net.eval()
#     if not cpu:
#         net = net.cuda()
#     stride = 8
#     upsample_ratio = 4
#     num_keypoints = Pose.num_kpts
#     i = 0
#     # prev_action = 'not_fall'
#     for img in images:
#         orig_img = img.copy()
#         if i % 1 == 0:
#             heatmaps, pafs, scale, pad = infer_fast(net, img, height_size, stride, upsample_ratio, cpu)
#             total_keypoints_num = 0
#             all_keypoints_by_type = []
#             for kpt_idx in range(num_keypoints):
#                 total_keypoints_num += extract_keypoints(heatmaps[:, :, kpt_idx], all_keypoints_by_type,
#                                                          total_keypoints_num)
#             pose_entries, all_keypoints = group_keypoints(all_keypoints_by_type, pafs, demo=True)
#             for kpt_id in range(all_keypoints.shape[0]):
#                 all_keypoints[kpt_id, 0] = (all_keypoints[kpt_id, 0] * stride / upsample_ratio - pad[1]) / scale
#                 all_keypoints[kpt_id, 1] = (all_keypoints[kpt_id, 1] * stride / upsample_ratio - pad[0]) / scale
#             current_poses = []
#             for n in range(len(pose_entries)):
#                 if len(pose_entries[n]) == 0:
#                     continue
#                 pose_keypoints = np.ones((num_keypoints, 2), dtype=np.int32) * -1
#                 for kpt_id in range(num_keypoints):
#                     if pose_entries[n][kpt_id] != -1.0:  # keypoint was found
#                         pose_keypoints[kpt_id, 0] = int(all_keypoints[int(pose_entries[n][kpt_id]), 0])
#                         pose_keypoints[kpt_id, 1] = int(all_keypoints[int(pose_entries[n][kpt_id]), 1])
#                 pose = Pose(pose_keypoints, pose_entries[n][18])
#                 if len(pose.getKeyPoints()) >= 10:
#                     current_poses.append(pose)
#             for pose in current_poses:
#                 pose.img_pose = pose.draw(img, show_draw=True)
#                 crown_proportion = pose.bbox[2] / pose.bbox[3]  # 宽高比
#                 # 预测是否跌倒
#                 pose = action_detect(action_net, pose, crown_proportion)
#                 # if pose.pose_action == 'fall':
#                 #     if prev_action != 'fall':
#                 #         # 从非跌倒变为跌倒，保存这一帧
#                 #         cv2.imwrite('output/fall/images/' + str(i) + '.JPG', orig_img)  # 保存变化前的原始图片
#                 #     prev_action = 'fall'
#                 # else:
#                 #     prev_action = 'not_fall'
#                 if pose.pose_action == 'fall':
#                     # pass
#                     if prev_action != 'fall':
#                     # 从非跌倒变为跌倒，保存这一帧
#                     #     cv2.imwrite('output/fall/images/' + str(i) + '.JPG', orig_img)  # 保存变化前的原始图片
#                     #     insert_data()
#                         image_url = 'output/fall/images/' + str(i) + '.JPG'
#                         # upload_image_to_server()
#                         cv2.imwrite(image_url, orig_img)  # 保存变化前的原始图片
#                         local_image_path = 'output/fall/images/' + str(i) + '.JPG'
#                         # uploaded_image_url = upload_image_to_server(local_image_path, '0001')
#                         # print("Uploaded Image URL:", uploaded_image_url)
#                         # 假设这些值需要从某处获取或已经定义
#                         camera_id = '摄像头4'
#                         location = '畅远楼'
#                         appeal_content = '检测到摔倒事件'
#                         appellant = '自动监测系统'
#                         staff_number = '系统'
#                         school_name = '高校一号'
#                         # 调用insert_data函数插入数据到数据库
#                         # insert_data(
#                         #     img_url=uploaded_image_url,
#                         #     camera=camera_id,
#                         #     address=location,
#                         #     appeal_content=appeal_content,
#                         #     appellant=appellant,
#                         #     staff_number=staff_number,
#                         #     school=school_name
#                         # )
#                     prev_action = 'fall'
#                     cv2.rectangle(img, (pose.bbox[0], pose.bbox[1]),
#                                   (pose.bbox[0] + pose.bbox[2], pose.bbox[1] + pose.bbox[3]), (0, 0, 255), thickness=3)
#                     cv2.putText(img, 'state: {}'.format(pose.pose_action), (pose.bbox[0], pose.bbox[1] - 16),
#                                 cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 255), 2)
#                     # cv2.imshow('Lightweight Human Pose Estimation Python from yzy', img)
#                     # cv2.imwrite('output/fall/images/' + str(i) + '.JPG', img)  ## img为imshow函数传入的img
#                 else:
#                     prev_action = 'not_fall'
#                     cv2.rectangle(img, (pose.bbox[0], pose.bbox[1]),
#                                   (pose.bbox[0] + pose.bbox[2], pose.bbox[1] + pose.bbox[3]), (0, 255, 0))
#                     cv2.putText(img, 'state: {}'.format(pose.pose_action), (pose.bbox[0], pose.bbox[1] - 16),
#                                 cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 255, 0),2)
#
#             img = cv2.addWeighted(orig_img, 0.6, img, 0.4, 0)
#             cv2.imshow('Lightweight Human Pose Estimation Python from yzy', img)
#             # cv2.imwrite('output/fall/images/'+str(i)+'.JPG',img) ## img为imshow函数传入的img
#             cv2.waitKey(1)
#         i += 1
#     cv2.destroyAllWindows()
import cv2
import numpy as np
from PIL import Image

def run_demo(net, action_net, images, height_size, cpu):
    # net 提取关键点
    # action_net 跌倒预测
    net = net.eval()
    if not cpu:
        net = net.cuda()
    stride = 8
    upsample_ratio = 4
    num_keypoints = Pose.num_kpts
    i = 0
    prev_action = 'not_fall'
    frames = []  # 用于保存每一帧图像

    for img in images:
        orig_img = img.copy()
        if i % 1 == 0:
            heatmaps, pafs, scale, pad = infer_fast(net, img, height_size, stride, upsample_ratio, cpu)
            total_keypoints_num = 0
            all_keypoints_by_type = []
            for kpt_idx in range(num_keypoints):
                total_keypoints_num += extract_keypoints(heatmaps[:, :, kpt_idx], all_keypoints_by_type,
                                                         total_keypoints_num)
            pose_entries, all_keypoints = group_keypoints(all_keypoints_by_type, pafs, demo=True)
            for kpt_id in range(all_keypoints.shape[0]):
                all_keypoints[kpt_id, 0] = (all_keypoints[kpt_id, 0] * stride / upsample_ratio - pad[1]) / scale
                all_keypoints[kpt_id, 1] = (all_keypoints[kpt_id, 1] * stride / upsample_ratio - pad[0]) / scale
            current_poses = []
            for n in range(len(pose_entries)):
                if len(pose_entries[n]) == 0:
                    continue
                pose_keypoints = np.ones((num_keypoints, 2), dtype=np.int32) * -1
                for kpt_id in range(num_keypoints):
                    if pose_entries[n][kpt_id] != -1.0:  # keypoint was found
                        pose_keypoints[kpt_id, 0] = int(all_keypoints[int(pose_entries[n][kpt_id]), 0])
                        pose_keypoints[kpt_id, 1] = int(all_keypoints[int(pose_entries[n][kpt_id]), 1])
                pose = Pose(pose_keypoints, pose_entries[n][18])
                if len(pose.getKeyPoints()) >= 10:
                    current_poses.append(pose)
            for pose in current_poses:
                pose.img_pose = pose.draw(img, show_draw=True)
                crown_proportion = pose.bbox[2] / pose.bbox[3]  # 宽高比
                # 预测是否跌倒
                pose = action_detect(action_net, pose, crown_proportion)
                if pose.pose_action == 'fall':
                    if prev_action != 'fall':
                        image_url = 'output/fall/images/' + str(i) + '.JPG'
                        cv2.imwrite(image_url, orig_img)  # 保存变化前的原始图片
                    prev_action = 'fall'
                    cv2.rectangle(img, (pose.bbox[0], pose.bbox[1]),
                                  (pose.bbox[0] + pose.bbox[2], pose.bbox[1] + pose.bbox[3]), (0, 0, 255), thickness=3)
                    cv2.putText(img, 'state: {}'.format(pose.pose_action), (pose.bbox[0], pose.bbox[1] - 16),
                                cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 0, 255), 2)
                else:
                    prev_action = 'not_fall'
                    cv2.rectangle(img, (pose.bbox[0], pose.bbox[1]),
                                  (pose.bbox[0] + pose.bbox[2], pose.bbox[1] + pose.bbox[3]), (0, 255, 0))
                    cv2.putText(img, 'state: {}'.format(pose.pose_action), (pose.bbox[0], pose.bbox[1] - 16),
                                cv2.FONT_HERSHEY_COMPLEX, 0.5, (0, 255, 0), 2)

            img = cv2.addWeighted(orig_img, 0.6, img, 0.4, 0)
            cv2.imshow('Lightweight Human Pose Estimation Python from zql', img)
            frames.append(img)  # 保存当前帧
            cv2.waitKey(1)
        i += 1
    cv2.destroyAllWindows()

    # 将帧保存为GIF
    gif_path = 'output/demo.gif'
    pil_images = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in frames]  # 转换为PIL.Image对象
    pil_images[0].save(gif_path, save_all=True, append_images=pil_images[1:], loop=0, duration=100)

    print(f"GIF saved to {gif_path}")
def detect_main(video_source=''):
    parser = argparse.ArgumentParser(
        description='''AI for detect pose.''')
    # 模型文件的路径
    parser.add_argument('--checkpoint-path', type=str, default='openpose.jit',
                        help='path to the checkpoint')
    # 指定网络输入层的高度大小
    parser.add_argument('--height-size', type=int, default=256, help='network input layer height size')
    # 用来指定视频文件的路径
    parser.add_argument('--video', type=str, default='', help='path to video file or camera id')
    # 在cpu 还是在gpu上运行
    parser.add_argument('--cpu', default=True, action='store_true', help='run network inference on cpu')
    args = parser.parse_args()
    args.video = video_source
    # 加载已有模型
    net = jit.load('models/openpose1.jit')
    action_net = jit.load('models/action1.jit')
    # 处理每帧以进行姿态估计和动作检测，并使用结果对帧进行可视化注释
    frame_provider = VideoReader(args.video, args.video)
    # 调用已有模型
    run_demo(net, action_net, frame_provider, args.height_size, args.cpu)
if __name__ == '__main__':
    detect_main(video_source='./data/fall/videos/fall.mp4')