<!--
 * @Copyright: qiuzhi.tech
 * @Author: hanyang
 * @Date: 2025-09-08 17:30:20
 * @LastEditTime: 2025-09-10 16:47:25
-->

## 机械臂一控一
数据采集格式如下:
```bash
Messages ([Schema] /channel_name):
* [FloatArray] /arm/lead/joint_pos
* [FloatArray] /arm/lead/joint_vel
* [FloatArray] /arm/lead/joint_eff
* [FloatArray] /arm/follow/joint_pos
* [FloatArray] /arm/follow/joint_vel
* [FloatArray] /arm/follow/joint_eff
* [Pose] /arm/lead/flange_pose
* [Pose] /arm/follow/flange_pose
* [Pose] /arm/lead/end_pose
* [Pose] /arm/follow/end_pose
* [FloatArray] /eef/lead/joint_pos
* [FloatArray] /eef/lead/joint_vel
* [FloatArray] /eef/lead/joint_eff
* [FloatArray] /eef/follow/joint_pos
* [FloatArray] /eef/follow/joint_vel
* [FloatArray] /eef/follow/joint_eff
Attachments: ([media_type] name)
* [video/mp4;codecs="avc1.4d002a"] `/cam/follow/video`
* [video/mp4;codecs="avc1.4d002a"] `/cam/env/video`
```
