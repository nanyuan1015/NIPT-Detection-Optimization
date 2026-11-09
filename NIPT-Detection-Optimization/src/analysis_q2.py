import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from scipy.stats import norm
import warnings
import os
import sys

warnings.filterwarnings('ignore')

# -------------------------- 路径配置 --------------------------
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
code_file_path = os.path.abspath(__file__)
code_dir = os.path.join(project_root, "results", "question2")
os.makedirs(code_dir, exist_ok=True)
os.chdir(code_dir)

print(f"=== 路径配置 ===")
print(f"代码文件路径：{code_file_path}")
print(f"数据读取/保存目录：{code_dir}")
print(f"=" * 50)

# -------------------------- 1. 数据输入与依赖检查 --------------------------
# 中文字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 检查问题1预处理数据
problem1_data_path = os.path.join(project_root, "results", "question1", "问题1_预处理数据.csv")
if not os.path.exists(problem1_data_path):
    print(f"❌ 错误：未找到问题1预处理数据文件！")
    print(f"   请先运行问题1代码，生成 {os.path.basename(problem1_data_path)} 到代码目录")
    sys.exit()

# 读取数据并验证Y浓度单位
model_data = pd.read_csv(problem1_data_path, encoding='utf-8')
print(f"✅ 成功读取问题1预处理数据，数据行数：{len(model_data)}")

# 自动转换Y浓度单位（小数→百分比）
if 'Y染色体浓度' in model_data.columns:
    y_max = model_data['Y染色体浓度'].max()
    if y_max < 10:  # 若最大值<10，判定为小数形式（如0.04=4%）
        print(f"⚠️  检测到Y浓度为小数形式（最大值={y_max:.4f}），自动×100转换为百分比")
        model_data['Y染色体浓度'] *= 100
    print(f"Y染色体浓度统计：均值={model_data['Y染色体浓度'].mean():.2f}%，最大值={model_data['Y染色体浓度'].max():.2f}%")

# 配置混合效应模型系数
problem1_result_path = os.path.join(project_root, "results", "question1", "问题1_控制台输出结果.txt")
mixed_coef = None

# 优先从问题1结果文件提取系数
if os.path.exists(problem1_result_path):
    with open(problem1_result_path, 'r', encoding='utf-8') as f:
        content = f.read()
        import re
        coef_pattern = r'([a-zA-Z_]+)\s+([-]?\d+\.\d+)'
        coef_matches = re.findall(coef_pattern, content)
        coef_map = {'Intercept':'Intercept', '孕周_小数':'孕周_小数', '孕妇BMI':'BMI指标', '孕周_BMI交互':'孕周_BMI交互'}
        mixed_coef = {coef_map[name]:float(value) for name, value in coef_matches if name in coef_map}
        print(f"✅ 从问题1提取系数：{mixed_coef}")

# 若提取失败，使用临床合理系数
if not mixed_coef or len(mixed_coef) < 4:
    print(f"⚠️  自动提取失败，使用临床合理系数（替换为问题1实际结果！）")
    mixed_coef = {
        'Intercept': 2.0,        # 基础Y浓度（2%）
        '孕周_小数': 0.2,        # 每周增加0.2%
        'BMI指标': -0.05,       # BMI每增1，Y浓度降0.05%
        '孕周_BMI交互': 0.001    # 弱化BMI负向影响
    }
print(f"最终模型系数：{mixed_coef}")

# 提取孕妇核心信息
if '孕妇BMI' not in model_data.columns:
    print(f"❌ 错误：数据中无'孕妇BMI'列，实际列名：{model_data.columns.tolist()}")
    sys.exit()

preg_info = model_data.groupby('孕妇代码').agg({
    '孕妇BMI': 'mean',        # BMI均值
    '孕周_小数': list,        # 所有检测孕周
    'Y染色体浓度': list       # 所有检测Y浓度（已转百分比）
}).reset_index()
preg_info.columns = ['孕妇代码', 'BMI均值', '孕周列表', 'Y浓度列表']
print(f"有效孕妇总数：{len(preg_info)}")

# -------------------------- 2. 核心函数（修复版） --------------------------
def calculate_reach_time(bmi_mean, week_list, y_list, preg_code):
    """计算达标时间（修复brentq符号错误问题）"""
    # 过滤无效记录
    valid_pairs = [(w, y) for w, y in zip(week_list, y_list) if not (np.isnan(w) or np.isnan(y))]
    if len(valid_pairs) < 2:
        print(f"⚠️  孕妇{str(preg_code)}：有效记录<2条，返回25周")
        return 25
    
    sorted_weeks, sorted_ys = zip(*sorted(valid_pairs))
    sorted_weeks, sorted_ys = np.array(sorted_weeks), np.array(sorted_ys)
    max_y = np.max(sorted_ys)
    print(f"孕妇{str(preg_code)}：最大Y浓度={max_y:.2f}%，孕周范围=[{sorted_weeks.min():.1f},{sorted_weeks.max():.1f}]")

    # 情况1：检测数据中达标（Y≥4%）
    if max_y >= 4:
        try:
            interp_func = interp1d(sorted_weeks, sorted_ys, kind='linear', fill_value='extrapolate')
            # 检查端点符号是否不同
            f_min = interp_func(sorted_weeks.min()) - 4
            f_max = interp_func(sorted_weeks.max()) - 4
            
            if np.sign(f_min) == np.sign(f_max):
                # 所有点都在阈值上方，取最小孕周
                if f_min > 0:
                    print(f"孕妇{str(preg_code)}：所有检测点均达标，取最小孕周={sorted_weeks.min():.2f}")
                    return min(sorted_weeks.min(), 25)
                else:
                    # 所有点都在阈值下方（理论上不会发生，因为max_y >=4）
                    print(f"孕妇{str(preg_code)}：插值异常，取最大孕周={sorted_weeks.max():.2f}")
                    return min(sorted_weeks.max(), 25)
            
            reach_time = brentq(lambda x: interp_func(x)-4, sorted_weeks.min(), sorted_weeks.max())
            print(f"孕妇{str(preg_code)}：{reach_time:.2f}周达标（检测数据插值）")
            return min(reach_time, 25)
        except Exception as e:
            first_reach_idx = np.where(sorted_ys >= 4)[0][0]
            first_reach_time = sorted_weeks[first_reach_idx]
            print(f"孕妇{str(preg_code)}：插值失败({str(e)})，取首个达标周={first_reach_time:.2f}")
            return min(first_reach_time, 25)
    
    # 情况2：模型预测25周内是否达标
    print(f"孕妇{str(preg_code)}：检测未达标，模型预测25周内Y浓度")
    predict_weeks = np.linspace(sorted_weeks.max(), 25, 50)
    predict_ys = (mixed_coef['Intercept'] +
                  mixed_coef['孕周_小数']*predict_weeks +
                  mixed_coef['BMI指标']*bmi_mean +
                  mixed_coef['孕周_BMI交互']*predict_weeks*bmi_mean)
    max_predict_y = np.max(predict_ys)
    min_predict_y = np.min(predict_ys)
    print(f"孕妇{str(preg_code)}：预测Y浓度范围=[{min_predict_y:.2f}%, {max_predict_y:.2f}%]")

    # 检查是否有达标可能
    if max_predict_y < 4:
        print(f"孕妇{str(preg_code)}：25周内预测始终<4%，返回25周")
        return 25
    if min_predict_y >= 4:
        print(f"孕妇{str(preg_code)}：预测始终≥4%，取最小预测孕周={predict_weeks.min():.2f}")
        return min(predict_weeks.min(), 25)

    # 正常情况：存在交叉点
    try:
        interp_func = interp1d(predict_weeks, predict_ys, kind='linear')
        reach_time = brentq(lambda x: interp_func(x) - 4, predict_weeks.min(), predict_weeks.max())
        print(f"孕妇{str(preg_code)}：模型预测{reach_time:.2f}周达标")
        return min(reach_time, 25)
    except Exception as e:
        print(f"孕妇{str(preg_code)}：预测插值失败({str(e)})，返回25周")
        return 25

def risk_score(reach_time):
    """风险得分（修正检测上限为25周）"""
    return 1 if reach_time <=12 else 3 if reach_time <=25 else 5

# -------------------------- 3. 数据预处理 --------------------------
print(f"\n=== 开始计算所有孕妇达标时间 ===")
preg_info['达标时间'] = preg_info.apply(
    lambda x: calculate_reach_time(x['BMI均值'], x['孕周列表'], x['Y浓度列表'], x['孕妇代码']),
    axis=1
)
preg_info['风险得分'] = preg_info['达标时间'].apply(risk_score)

# 输出风险分布（验证是否有正常达标样本）
print(f"\n=== 风险等级分布 ===")
risk_dist = preg_info['风险得分'].value_counts().sort_index()
for risk, count in risk_dist.items():
    risk_label = {1:'低风险（≤12周）', 3:'高风险（12-25周）', 5:'极高风险（>25周）'}[risk]
    print(f"  {risk_label}：{count}人（{count/len(preg_info)*100:.1f}%）")

# 筛选有效数据（BMI≥20）
preg_info = preg_info[preg_info['BMI均值'] >=20]
print(f"\n有效孕妇数（BMI≥20）：{len(preg_info)}")
if len(preg_info) <10:
    print(f"⚠️  警告：样本数过少，可能影响聚类结果！")

# -------------------------- 4. 聚类分组与最佳时点优化 --------------------------
# 参数配置
K = 4  # 聚类组数
RISK_WEIGHT = 2  # 风险权重
SCALER = StandardScaler()
TARGET_PROB = 0.9  # 达标概率≥90%
DETECTION_ERROR = 0.5  # 检测误差±0.5%
VALID_TIME_RANGE = [10,25]

# 聚类特征预处理
cluster_features = preg_info[['BMI均值', '风险得分']].copy()
cluster_features_scaled = SCALER.fit_transform(cluster_features)
cluster_features_scaled[:,1] *= RISK_WEIGHT  # 放大风险影响

# 肘部法则图（验证K=4合理性）
inertia = []
for k in range(2,7):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(cluster_features_scaled)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8,4))
plt.plot(range(2,7), inertia, marker='o', color='#1f77b4', linewidth=2)
plt.xlabel('聚类组数K', fontsize=12)
plt.ylabel('簇内平方和', fontsize=12)
plt.title('K-means肘部法则（最优K=4）', fontsize=14)
plt.grid(alpha=0.3)
plt.savefig(os.path.join(code_dir, '问题2_肘部图.png'), dpi=300, bbox_inches='tight')
plt.close()
print(f"\n✅ 肘部图已保存")

# 5.1 K-means聚类
kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
preg_info['聚类标签'] = kmeans.fit_predict(cluster_features_scaled)

# 计算分组指标（按BMI升序）
group_metrics = []
for label in sorted(preg_info['聚类标签'].unique()):
    group_data = preg_info[preg_info['聚类标签']==label]
    bmi_min, bmi_max = round(group_data['BMI均值'].min(),1), round(group_data['BMI均值'].max(),1)
    bmi_range = f"[{bmi_min}, {bmi_max})" if label!=K-1 else f"[{bmi_min}, 45.0]"
    group_metrics.append({
        '分组':f'组{label+1}',
        'BMI区间':bmi_range,
        'BMI均值':round(group_data['BMI均值'].mean(),2),
        '平均达标时间（周）':round(group_data['达标时间'].mean(),2),
        '平均风险得分':round(group_data['风险得分'].mean(),2),
        '样本数':len(group_data)
    })

# 按BMI排序并重新编号
group_df = pd.DataFrame(group_metrics).sort_values('BMI均值').reset_index(drop=True)
for idx in range(len(group_df)):
    group_df.loc[idx, '分组'] = f'组{idx+1}'

print(f"\n=== BMI分组结果 ===")
print(group_df[['分组','BMI区间','BMI均值','平均达标时间（周）','平均风险得分','样本数']].to_string(index=False))

# 5.2 优化最佳NIPT时点
def optimize_best_time(group_data):
    """计算满足达标概率≥90%的最小时点"""
    avg_bmi = group_data['BMI均值'].mean()
    
    def get_prob(T):
        """达标概率计算（正态分布）"""
        y_mean = (mixed_coef['Intercept'] + mixed_coef['孕周_小数']*T + 
                  mixed_coef['BMI指标']*avg_bmi + mixed_coef['孕周_BMI交互']*T*avg_bmi)
        return 1 - norm.cdf((4 - y_mean)/DETECTION_ERROR)
    
    # 精细遍历找最小时点
    best_T = VALID_TIME_RANGE[1]
    for T in np.arange(VALID_TIME_RANGE[0], VALID_TIME_RANGE[1]+0.1, 0.1):
        if get_prob(T)>=TARGET_PROB:
            best_T = T
            break
    return round(best_T,2), round(get_prob(best_T),4)

# 批量计算每组最佳时点
print(f"\n=== 计算最佳NIPT时点 ===")
group_df[['最佳时点（周）','达标概率']] = None
for idx, row in group_df.iterrows():
    label = int(row['分组'].replace('组',''))-1
    group_data = preg_info[preg_info['聚类标签']==label]
    best_time, prob = optimize_best_time(group_data)
    group_df.loc[idx, '最佳时点（周）'] = best_time
    group_df.loc[idx, '达标概率'] = prob
    print(f"{row['分组']}：最佳时点={best_time}周，达标概率={prob*100:.1f}%")

# -------------------------- 6. 检测误差影响分析 --------------------------
def analyze_error_impact(group_df):
    """分析检测误差对最佳时点和风险的影响"""
    error_results = []
    for idx, row in group_df.iterrows():
        group_name = row['分组']
        label = int(group_name.replace('组', '')) - 1
        group_data = preg_info[preg_info['聚类标签'] == label]
        avg_bmi = group_data['BMI均值'].mean()
        original_time = row['最佳时点（周）']
        
        # 模拟检测误差
        np.random.seed(42)
        error = np.random.normal(0, DETECTION_ERROR, len(group_data))
        
        # 重新计算误差后的达标时间
        reach_time_with_error = []
        for _, preg in group_data.iterrows():
            if abs(mixed_coef['孕周_小数']) < 1e-6:
                delta_T = 0
            else:
                delta_T = error[list(group_data.index).index(preg.name)] / mixed_coef['孕周_小数']
            new_reach_time = max(VALID_TIME_RANGE[0], min(preg['达标时间'] + delta_T, VALID_TIME_RANGE[1]))
            reach_time_with_error.append(new_reach_time)
        
        # 误差后指标
        avg_reach_error = round(np.mean(reach_time_with_error), 2)
        avg_risk_error = round(np.mean([risk_score(t) for t in reach_time_with_error]), 2)
        
        # 重新优化误差后的最佳时点
        def get_prob_error(T):
            y_mean = (mixed_coef['Intercept'] +
                      mixed_coef['孕周_小数'] * T +
                      mixed_coef['BMI指标'] * avg_bmi +
                      mixed_coef['孕周_BMI交互'] * T * avg_bmi)
            prob = 1 - norm.cdf((4 - y_mean) / (DETECTION_ERROR * 1.2))
            return prob
        
        best_time_error = VALID_TIME_RANGE[1]
        for T in np.arange(VALID_TIME_RANGE[0], VALID_TIME_RANGE[1] + 0.1, 0.1):
            if get_prob_error(T) >= TARGET_PROB:
                best_time_error = T
                break
        
        # 统计变化
        time_fluctuation = round(abs(best_time_error - original_time), 2)
        risk_change_rate = round((avg_risk_error - row['平均风险得分']) / row['平均风险得分'] * 100, 2)
        
        error_results.append({
            '分组': group_name,
            '原最佳时点（周）': original_time,
            '误差后最佳时点（周）': round(best_time_error, 2),
            '时点波动（周）': time_fluctuation,
            '原平均风险': row['平均风险得分'],
            '误差后平均风险': avg_risk_error,
            '风险变化率（%）': risk_change_rate
        })
    return pd.DataFrame(error_results)

# 执行误差分析
error_analysis_df = analyze_error_impact(group_df)
print("\n=== 检测误差影响分析 ===")
print(error_analysis_df[['分组', '原最佳时点（周）', '误差后最佳时点（周）', '时点波动（周）', '风险变化率（%）']].to_string(index=False))

# -------------------------- 7. 结果可视化与保存 --------------------------
# 7.1 分组-达标时间散点图
plt.figure(figsize=(12, 6))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
markers = ['o', 's', '^', 'D']

for idx, (_, row) in enumerate(group_df.iterrows()):
    group_name = row['分组']
    label = int(group_name.replace('组', '')) - 1
    group_data = preg_info[preg_info['聚类标签'] == label]
    
    # 绘制散点
    plt.scatter(
        group_data['BMI均值'],
        group_data['达标时间'],
        c=colors[idx],
        marker=markers[idx],
        s=40,
        alpha=0.6,
        label=f"{group_name}（{row['BMI区间']}，n={row['样本数']}）"
    )
    
    # 标注最佳时点
    plt.scatter(
        row['BMI均值'],
        row['最佳时点（周）'],
        c=colors[idx],
        marker='*',
        s=200,
        edgecolors='black',
        linewidth=1.5,
        label=f"{group_name}最佳时点（{row['最佳时点（周）']}周）"
    )

# 风险分级线
plt.axhline(y=12, color='green', linestyle='--', alpha=0.8, linewidth=2, label='低风险线（≤12周）')
plt.axhline(y=25, color='red', linestyle='--', alpha=0.8, linewidth=2, label='检测上限（25周）')

# 图表标注
plt.xlabel('孕妇BMI均值（kg/m²）', fontsize=12)
plt.ylabel('达标时间/最佳NIPT时点（周）', fontsize=12)
plt.title('男胎孕妇BMI分组与最佳NIPT时点分布', fontsize=14)
plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(alpha=0.3)
plt.tight_layout()
scatter_plot_path = os.path.join(code_dir, '问题2_分组散点图.png')
plt.savefig(scatter_plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"\n✅ 分组散点图已保存：{scatter_plot_path}")

# 7.2 误差影响柱状图
plt.figure(figsize=(10, 6))
x = np.arange(len(error_analysis_df))
width = 0.35

bars1 = plt.bar(
    x - width/2,
    error_analysis_df['原平均风险'],
    width,
    label='误差前平均风险',
    alpha=0.8,
    color='skyblue',
    edgecolor='black'
)
bars2 = plt.bar(
    x + width/2,
    error_analysis_df['误差后平均风险'],
    width,
    label='误差后平均风险',
    alpha=0.8,
    color='lightcoral',
    edgecolor='black'
)

# 添加数值标签
for bar in bars1:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.05,
             f'{height:.2f}', ha='center', va='bottom', fontsize=10)
for bar in bars2:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 0.05,
             f'{height:.2f}', ha='center', va='bottom', fontsize=10)

# 图表标注
plt.xlabel('BMI分组', fontsize=12)
plt.ylabel('平均风险得分', fontsize=12)
plt.title('检测误差对各组平均风险的影响', fontsize=14)
plt.xticks(x, error_analysis_df['分组'])
plt.legend()
plt.grid(alpha=0.3, axis='y')
plt.tight_layout()
error_plot_path = os.path.join(code_dir, '问题2_误差影响图.png')
plt.savefig(error_plot_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 误差影响图已保存：{error_plot_path}")

# 7.3 保存结果数据
final_result_path = os.path.join(code_dir, '问题2_分组时点结果.csv')
group_df.to_csv(final_result_path, index=False, encoding='utf-8-sig')

error_result_path = os.path.join(code_dir, '问题2_误差分析结果.csv')
error_analysis_df.to_csv(error_result_path, index=False, encoding='utf-8-sig')

preg_detail_path = os.path.join(code_dir, '问题2_孕妇分组详情.csv')
preg_info.to_csv(preg_detail_path, index=False, encoding='utf-8-sig')

print(f"\n🎉 所有结果已保存到代码目录：{code_dir}")
print(f"1. {os.path.basename(final_result_path)} - 分组与最佳时点核心结果")
print(f"2. {os.path.basename(error_result_path)} - 检测误差影响分析")
print(f"3. {os.path.basename(preg_detail_path)} - 孕妇分组详情数据")
print(f"4. 问题2_肘部图.png - K-means肘部法则图")
print(f"5. 问题2_分组散点图.png - 分组与最佳时点散点图")
print(f"6. 问题2_误差影响图.png - 误差影响分析图")

# 打印最终核心结论
print(f"\n=== 问题2核心结论 ===")
for _, row in group_df.iterrows():
    print(f"{row['分组']}（BMI{row['BMI区间']}）：")
    print(f"  - 平均达标时间：{row['平均达标时间（周）']}周")
    print(f"  - 最佳NIPT时点：{row['最佳时点（周）']}周（达标概率{row['达标概率']*100:.1f}%）")
    print(f"  - 平均风险得分：{row['平均风险得分']}（1=低风险，3=高风险，5=极高风险）")
