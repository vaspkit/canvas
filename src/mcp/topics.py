"""Bilingual research terms and discovery metadata for native operations."""

# One row per operation. Outputs use the public discovery vocabulary.
_ROWS = """
acoustics table sound_velocity ; 声速|声学各向异性
active_learning.calibrate-disagreement table calibration ; 分歧标定|不确定度标定
active_learning.campaign campaign campaign_state ; 主动学习|迭代训练
active_learning.explore structure candidates ; 主动学习探索|采样探索
active_learning.import-labels labeled_structures dataset ; 标签导入|导入标注
active_learning.label-vasp structure labels ; vasp标注|第一性原理标注
active_learning.measure-feedback dataset label_errors ; 标注误差|主动学习反馈
active_learning.refresh-feedback dataset label_errors ; 更新反馈|刷新反馈
active_learning.select structure candidates ; 去重选样|主动学习选样
active_learning.train dataset committee ; 委员会训练|训练委员会
anharmonic structure thermal_conductivity ; ifc3|热导率|导热|非谐|三阶力常数|thermal conductivity
atomistic structure free_energy ; 原子模拟|热力学积分|增强采样
battery table voltage capacity ionic_conductivity ; 电池|嵌入电压|比容量
cluster_expansion table cluster_expansion ; 团簇展开
dislocation table peierls ; 位错|派尔斯势垒
hydrogen table trapping ; 氢陷阱|氢占位
coexistence structure melting_temperature interface_velocity ; 固液界面|共存|熔点
convergence structure convergence_scan ; 收敛扫描|参数收敛
crystor composition candidates ; 晶体搜索|结构预测|随机结构
database database records ; 数据库|查询记录
diffraction structure diffraction ; 衍射|粉末衍射
defect structure formation_energy migration_barrier ; 缺陷|空位|形成能|能垒|formation energy|migration barrier
piezoelectricity structure polarization elastic_constants ; 压电|逆压电|机电耦合
ferroelectricity structure energy polarization ; 铁电|双势阱|极化翻转|电滞回线|hysteresis|temperature_scan|pyroelectric|local_polarization|phase_transition|electrocaloric|domain_wall|wall_migration|畴壁能|畴壁迁移|热释电|铁电畴|居里温度|电卡
polarization structure polarization dielectric born_charges ; 电极化|介电|玻恩有效电荷
fracture structure traction separation_work ; 断裂|开裂|牵引分离
free_energy table free_energy ; 自由能|伞形采样|重加权
gsfe structure stacking_fault_energy ; 层错|滑移|滑移势能面
interface structure adhesion interface_energy ; 界面|粘附|界面能
local_structure structure local_order ; 局域结构|近邻|共近邻
markov table transition_matrix ; 马尔可夫|跃迁矩阵
microkinetics table reaction_rate ; 微观动力学|反应速率
mc structure monte_carlo ; 短程有序|蒙特卡洛|退火
md structure trajectory ; 分子动力学|系综|分子模拟
mode_coupling structure mode_energy ; 模式耦合
vibronic table vibronic_spectrum ; 振电耦合
neb structure migration_barrier ; 能垒|过渡态|反应路径|migration barrier
phase table convex_hull phase_stability ; 相图|凸包|相稳定性
segregation structure segregation_energy ; 偏析|溶质偏聚
single_point structure energy forces stress ; 单点|能量|原子力|应力
sscha structure phonon_spectrum ; 自洽谐波|量子非谐
surface structure surface_energy ; 表面|表面能
tensile structure stress_strain strength ; 拉伸|剪切|理想强度
toec structure elastic_constants ; 三阶弹性|非线性弹性
train dataset model ; 训练势函数|模型训练|微调
unfolding structure unfolded_spectrum kdos ; 反折叠|声子展开
validation structure validation_report ; 模型验证|势函数比较|精度对照
md.angle_distribution trajectory angular_distribution ; 键角分布
md.atomic_displacement trajectory displacement ; 原子位移
md.atomic_msd trajectory msd ; 逐原子均方位移
md.bond_histogram trajectory bond_lengths ; 键长直方图
md.coordination_number trajectory coordination_number ; 配位数
md.crystallinity trajectory crystallinity ; 结晶度
md.diffusion_decomposition trajectory diffusion ; 扩散分解
md.diffusion_tensor trajectory diffusion_tensor ; 扩散张量
md.distinct_van_hove trajectory van_hove ; 异项范霍夫
md.dsf trajectory dynamic_structure_factor ; 动态结构因子
md.dynamic_coordination trajectory coordination_number ; 动态配位
md.four_point_susceptibility trajectory susceptibility ; 四点易感性
md.green_kubo_conductivity trajectory ionic_conductivity ; 电导率|格林久保电导
md.green_kubo_species trajectory ionic_conductivity ; 分物种电导
md.haven_ratio trajectory haven_ratio ; 海文比|haven ratio
md.hydrogen_bonds trajectory hydrogen_bonds ; 氢键
md.ion_hopping trajectory ion_hopping ; 离子跳跃
md.ionic_conductivity trajectory ionic_conductivity ; 离子电导|电导率
md.isf trajectory intermediate_scattering_function ; 中间散射函数
md.local_temperature trajectory local_temperature ; 局域温度|温度分布
md.layer_profile trajectory density_profile ; 分层密度|密度剖面
md.migration_network trajectory migration_network ; 跳跃网络|迁移网络
md.msd_fit trajectory diffusion ; 均方位移拟合|扩散拟合
md.non_affine trajectory non_affine_displacement ; 非仿射
md.non_gaussian trajectory non_gaussian_parameter ; 非高斯
md.pair_distances trajectory pair_distances ; 原子对距离
md.paired_residence trajectory residence_time ; 成对驻留
md.pcdat table rdf ; 配对关联文件|pcdat
md.residence trajectory residence_time ; 驻留时间
md.rmsd_rmsf trajectory rmsd rmsf ; 均方根偏差|均方根涨落
md.sdf trajectory spatial_distribution ; 空间分布函数
md.shear_viscosity trajectory shear_viscosity ; 剪切黏度|剪切粘度
md.site_occupancy trajectory site_occupancy ; 位点占据
md.sro trajectory short_range_order ; 短程有序|warren cowley
md.steinhardt trajectory bond_order ; 键序参数|steinhardt
md.steinhardt_series trajectory bond_order ; 键序时间序列
md.time_resolved_rdf trajectory rdf ; 径向分布|时间分辨径向分布
md.trajectory_export trajectory trajectory ; 轨迹导出
md.transport_convergence trajectory transport_convergence ; 输运收敛
md.transport_pool table transport_statistics ; 合并输运结果|副本合并
md.vacf trajectory vacf ; 速度自相关
md.van_hove trajectory van_hove ; 范霍夫|van hove
md.van_hove_series trajectory van_hove ; 范霍夫时间序列
md.vdos trajectory vdos ; 振动态密度|振动谱
md.velocity_spectrum trajectory velocity_spectrum ; 速度谱
md.onsager trajectory transport ; 多组分输运
md.current_spectrum trajectory current_spectrum ; 纵横流谱
md.whole_molecules trajectory trajectory ; 跨胞分子
md.slab_rdf trajectory rdf ; 受限体系径向分布
md.reactive_analysis trajectory species ; 反应与物种跟踪
md.four_point_structure trajectory four_point_structure ; 四点结构因子
md.cascade_damage trajectory cascade_damage ; 级联缺陷统计
md.concat trajectory trajectory ; 轨迹拼接
workflow workflow workflow_results ; 工作流|计算编排
workflow.status workflow_state run_status ; 工作流状态|进度
workflow.summary workflow_state workflow_results ; 工作流汇总
workflow.apply_strain structure structure ; 施加应变|晶胞形变
workflow.collect_structures structure candidates ; 收集结构
workflow.filter_candidates candidates candidates ; 候选过滤
workflow.materials_profile structure property_report ; 材料性质报告
workflow.remove_atoms structure structure ; 删除原子
workflow.replace_species structure structure ; 替换元素
workflow.select_candidates candidates candidates ; 候选筛选|候选排序
workflow.set_constraints structure structure ; 原子约束|固定原子
workflow.translate structure structure ; 平移结构
"""

CATALOG = {}
for _row in _ROWS.strip().splitlines():
    _fields, _terms = _row.split(" ; ")
    _operation, _input, _outputs = _fields.split(maxsplit=2)
    CATALOG[_operation] = (_input, _outputs, _terms)
