import cv2
import numpy as np
from modules.keypoints import BODY_PARTS_KPT_IDS, BODY_PARTS_PAF_IDS
class Pose:
    # 姿势中关键点的数量共18个
    num_kpts = 18
    last_id = -1
    color = [0, 224, 255]
    def __init__(self, keypoints, confidence):
        super().__init__()
        self.keypoints = keypoints
        self.confidence = confidence
        self.bbox = Pose.get_bbox(self.keypoints) # 在这里使用
        self.pose_action = None
        self.action_fall = None
        self.action_normal = None
        self.img_pose = None
        self.id = None
    # 装饰器用于表示一个方法是静态的，即它不依赖于类的实例
    @staticmethod
    def get_bbox(keypoints):
        # 计算并返回包围所有有效关键点的最小边界矩形框
        found_keypoints = np.zeros((np.count_nonzero(keypoints[:, 0] != -1), 2), dtype=np.int32)
        found_kpt_id = 0
        for kpt_id in range(Pose.num_kpts):
            if keypoints[kpt_id, 0] == -1:
                continue
            found_keypoints[found_kpt_id] = keypoints[kpt_id]
            found_kpt_id += 1
        # 这是通过检测所有有效的关键点（即坐标不为 -1）并使用 cv2.boundingRect 方法确定边界框
        bbox = cv2.boundingRect(found_keypoints)
        return bbox
    def getKeyPoints(self):
        points = []
        # 要连线的关键点如果不是-1的话，把它添加进来
        for part_id in range(len(BODY_PARTS_PAF_IDS) - 2):
            kpt_b_id = BODY_PARTS_KPT_IDS[part_id][1]
            global_kpt_b_id = self.keypoints[kpt_b_id, 0]
            if global_kpt_b_id != -1:
                points.append(self.keypoints[kpt_b_id])

        gcn_points = np.array(points)
        return gcn_points[:13]
    # 在输入图像上标记关键点和身体部位之间的连接线
    def draw(self, img,show_draw = True):
        iw, ih = self.bbox[2],self.bbox[3]
        w, h = 128, 128
        I = np.zeros((128, 128), dtype=np.uint8)
        if iw == 0 or ih == 0 or w == 0 or h == 0:
            print("error,width and height == 0")
        else:
            scale = min(float(w) / float(iw), float(h) / float(ih))  # 转换的最小比例
        for part_id in range(len(BODY_PARTS_PAF_IDS) - 2):
            kpt_a_id = BODY_PARTS_KPT_IDS[part_id][0]
            global_kpt_a_id = self.keypoints[kpt_a_id, 0]
            if global_kpt_a_id != -1:
                x_a, y_a = self.keypoints[kpt_a_id]
                x_a, y_a = int(x_a),int(y_a)
                if show_draw:
                    cv2.circle(img, (x_a, y_a), 3, Pose.color, -1)
                px_a, py_a = x_a-self.bbox[0], y_a-self.bbox[1]
                cv2.circle(I, (int(px_a*scale), int(py_a*scale)),3, [255, 255, 255] , -1)
            kpt_b_id = BODY_PARTS_KPT_IDS[part_id][1]
            global_kpt_b_id = self.keypoints[kpt_b_id, 0]
            if global_kpt_b_id != -1:
                x_b, y_b = self.keypoints[kpt_b_id]
                x_b, y_b = int(x_b),int(y_b)
                if show_draw:
                    cv2.circle(img, (x_b, y_b), 3, Pose.color, -1)
                px_b, py_b = x_b - self.bbox[0], y_b - self.bbox[1]
                cv2.circle(I, (int(px_b * scale), int(py_b * scale)), 3,[255, 255, 255], -1)
            if global_kpt_a_id != -1 and global_kpt_b_id != -1:
                if show_draw:
                    cv2.line(img, (x_a, y_a), (x_b, y_b), Pose.color, 2)
                cv2.line(I, (int(px_a*scale), int(py_a*scale)), (int(px_b*scale), int(py_b*scale)),[255, 255, 255], 2)
        return I
