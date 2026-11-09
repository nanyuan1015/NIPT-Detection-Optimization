import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.formula.api import mixedlm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from scipy import stats
import warnings
import re  # 导入正则表达式模块处理字符串
import os  # 用于确认代码目录，辅助验证文件保存位置

warnings.filterwarnings('ignore')  # 忽略无关警告

# -------------------------- 1. 基础配置与数据输入 --------------------------
# 中文字体设置（解决图表中文显示乱码）
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 打印代码当前运行目录（方便验证：输出文件会保存在此目录，即代码文件所在目录）
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
output_dir = os.path.join(project_root, "results", "question1")
os.makedirs(output_dir, exist_ok=True)
code_dir = output_dir
os.chdir(code_dir)
print(f"代码文件当前运行目录（输出文件将保存在此）：{code_dir}")

# 读取数据（使用绝对路径确保能找到Excel文件，根据你的实际路径修改）
input_path = os.path.join(project_root, "data", "input", "source_data.xlsx")
df = pd.read_excel(input_path, sheet_name="男胎检测数据", engine='openpyxl')
print(f"原始数据总行数：{len(df)}")


male_df = df[df['Y染色体浓度'].notna()].copy()  # 复制数据避免修改原文件
print(f"男胎原始样本数：{len(male_df)}")

# 提取核心列（使用实际列名）
core_cols = ['孕妇代码', '检测孕周', '孕妇BMI', 'Y染色体浓度']
male_df = male_df[core_cols]

# -------------------------- 2. 数据预处理（保持不变） --------------------------
# 孕周格式转换（增强版：处理包含字母w或其他非数字字符的情况）
def week_to_float(week_str):
    if pd.isna(week_str):
        return np.nan
    
    # 使用正则表达式提取所有数字和+号，去除其他字符（如w、空格等）
    week_str = str(week_str)
    cleaned = re.sub(r'[^0-9+]', '', week_str)  # 只保留数字和+号
    
    if '+' not in cleaned or len(cleaned.split('+')) != 2:
        return np.nan  # 无效格式返回缺失值
    
    week_part, day_part = cleaned.split('+')
    try:
        # 尝试转换为数字，防止空字符串或非数字情况
        return float(week_part) + float(day_part) / 7  # 1周 = 7天，天数转周小数
    except:
        return np.nan

# 转换孕周格式并删除原始列
male_df['孕周_小数'] = male_df['检测孕周'].apply(week_to_float)
male_df.drop('检测孕周', axis=1, inplace=True)  # 删除原格式列

# 缺失值处理
male_df = male_df.dropna(subset=['孕周_小数', '孕妇BMI', 'Y染色体浓度'])
print(f"剔除缺失值后男胎样本数：{len(male_df)}")

# 异常值处理
# 1. 孕周异常：剔除 < 10周或 > 25周
male_df = male_df[(male_df['孕周_小数'] >= 10) & (male_df['孕周_小数'] <= 25)]
# 2. Y浓度异常：剔除 > 15%和 < 0
male_df = male_df[(male_df['Y染色体浓度'] >= 0) & (male_df['Y染色体浓度'] <= 15)]
# 3. BMI异常：剔除 > 45
male_df = male_df[male_df['孕妇BMI'] <= 45]
print(f"剔除异常值后最终男胎样本数：{len(male_df)}")

# -------------------------- 3. 参数初始化与建模（修改算法部分） --------------------------
# 建模数据准备（添加交互项）
model_data = male_df.copy()
model_data['孕周_BMI交互'] = model_data['孕周_小数'] * model_data['孕妇BMI']

# 多重共线性检验
X = model_data[['孕周_小数', '孕妇BMI', '孕周_BMI交互']]
X_with_const = sm.add_constant(X)
vif_data = pd.DataFrame()
vif_data['特征'] = X.columns
vif_data['VIF'] = [variance_inflation_factor(X_with_const.values, i + 1) for i in range(len(X.columns))]
print("\n=== 多重共线性检验结果（VIF < 5为合格） ===")
print(vif_data)

# 检查是否存在严重多重共线性（VIF > 10）
high_vif = vif_data[vif_data['VIF'] > 10]
if not high_vif.empty:
    print("\n警告：存在严重多重共线性，可能影响模型稳定性：")
    print(high_vif)

# 核心参数
SIGNIFICANCE_ALPHA = 0.05
GROUP_VAR = '孕妇代码'
DEPENDENT_VAR = 'Y染色体浓度'
INDEPENDENT_VARS = ['孕周_小数', '孕妇BMI', '孕周_BMI交互']

# 3.1 多元线性回归模型
X_linear = sm.add_constant(model_data[INDEPENDENT_VARS])
y_linear = model_data[DEPENDENT_VAR]
linear_model = sm.OLS(y_linear, X_linear)
linear_result = linear_model.fit()

# 3.2 混合效应模型（改进收敛性）
mixed_formula = f"{DEPENDENT_VAR} ~ 孕周_小数 + 孕妇BMI + 孕周_BMI交互"

# 检查是否有足够的分组数据
group_counts = model_data[GROUP_VAR].value_counts()
valid_groups = sum(1 for count in group_counts if count >= 2)
print(f"\n有效分组数（每个孕妇至少2条记录）：{valid_groups}")

# 根据数据情况调整混合效应模型
if valid_groups < 5:  # 分组太少时使用更简单的模型设定
    print("分组数据不足，使用简化的混合效应模型")
    mixed_model = mixedlm(formula=mixed_formula, data=model_data, groups=model_data[GROUP_VAR],
                         re_formula="~1")  # 仅包含截距的随机效应
    # 使用不同的优化方法提高收敛性
    mixed_result = mixed_model.fit(method='powell', maxiter=1000)
else:
    mixed_model = mixedlm(formula=mixed_formula, data=model_data, groups=model_data[GROUP_VAR])
    mixed_result = mixed_model.fit(maxiter=1000)

# -------------------------- 4. 结果输出与文件保存（修复参数提取） --------------------------
# 4.1 模型系数与显著性
print("\n=== 多元线性回归模型结果 ===")
print(linear_result.summary().tables[1])
print(f"模型整体显著性（F检验p值）：{linear_result.f_pvalue:.6f}")
print(f"拟合优度R²：{linear_result.rsquared:.4f}")
print(f"调整后R²：{linear_result.rsquared_adj:.4f}")  # 新增调整后R²，更可靠

# 计算混合效应模型的伪R²（改进计算方式）
null_model = mixedlm(formula=f"{DEPENDENT_VAR} ~ 1", data=model_data, groups=model_data[GROUP_VAR]).fit()
pseudo_rsquared = 1 - (mixed_result.llf / null_model.llf)
pseudo_rsquared = max(pseudo_rsquared, 0.0)  # 确保伪R²不为负

print("\n=== 混合效应模型结果 ===")
print(mixed_result.summary().tables[1])
print(f"模型拟合优度伪R²：{pseudo_rsquared:.4f}")
print(f"个体差异标准差（μ_i）：{np.sqrt(mixed_result.cov_re.iloc[0, 0]):.4f}")

# 4.2 核心结论提取（修复参数名称问题）
# 兼容不同模型的参数名称
intercept_name = 'Intercept' if 'Intercept' in mixed_result.params.index else 'const'
beta0 = mixed_result.params[intercept_name]
beta1 = mixed_result.params['孕周_小数']
beta2 = mixed_result.params['孕妇BMI']
beta3 = mixed_result.params['孕周_BMI交互']

print(f"\n=== 问题1核心结论 ===")
print(f"1. 关系模型公式（混合效应模型）：")
print(f"   Y = {beta0:.4f} + {beta1:.4f}×孕周 + {beta2:.4f}×BMI + {beta3:.6f}×孕周×BMI")
print(f"2. 显著性检验：")
print(f"   - 孕周：系数{beta1:.4f}，p值{mixed_result.pvalues['孕周_小数']:.6f}，{'显著' if mixed_result.pvalues['孕周_小数'] < SIGNIFICANCE_ALPHA else '不显著'}")
print(f"   - BMI：系数{beta2:.4f}，p值{mixed_result.pvalues['孕妇BMI']:.6f}，{'显著' if mixed_result.pvalues['孕妇BMI'] < SIGNIFICANCE_ALPHA else '不显著'}")
print(f"   - 交互项：系数{beta3:.6f}，p值{mixed_result.pvalues['孕周_BMI交互']:.6f}，{'显著' if mixed_result.pvalues['孕周_BMI交互'] < SIGNIFICANCE_ALPHA else '不显著'}")
print(f"3. 模型拟合优度：混合效应模型伪R² = {pseudo_rsquared:.4f}，线性回归R² = {linear_result.rsquared:.4f}")

# 新增模型比较信息
print(f"\n模型比较：{'混合效应模型更优' if pseudo_rsquared > linear_result.rsquared else '线性回归模型更优'}")

# 4.3 可视化分析（优化预测曲线）
plt.figure(figsize=(12, 6))
model_data['BMI分组'] = pd.cut(
    model_data['孕妇BMI'],
    bins=[0, 28, 32, 36, 45],
    labels=['BMI<28', '28≤BMI<32', '32≤BMI<36', 'BMI≥36']
)
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
for (group, color) in zip(model_data['BMI分组'].cat.categories, colors):
    group_data = model_data[model_data['BMI分组'] == group]
    plt.scatter(
        group_data['孕周_小数'],
        group_data['Y染色体浓度'],
        c=color, label=group, alpha=0.6, s=30
    )

# 绘制预测曲线时添加置信区间
x_range = np.linspace(model_data['孕周_小数'].min(), model_data['孕周_小数'].max(), 100)
bmi_means = [24, 30, 34, 40]
for (bmi_mean, color) in zip(bmi_means, colors):
    # 计算预测值
    y_pred = (beta0 + beta1 * x_range + beta2 * bmi_mean + beta3 * x_range * bmi_mean)
    plt.plot(x_range, y_pred, c=color, linewidth=2, linestyle='--')
    
    # 简单估计的95%置信区间（基于残差标准差）
    residual_std = np.std(mixed_result.resid)
    plt.fill_between(x_range, y_pred - 1.96*residual_std, y_pred + 1.96*residual_std, 
                    color=color, alpha=0.1)

plt.axhline(y=4, color='black', linestyle='-', alpha=0.8, label='Y浓度达标线（4%）')
plt.xlabel('孕周（小数）', fontsize=12)
plt.ylabel('胎儿Y染色体浓度（%）', fontsize=12)
plt.title('胎儿Y染色体浓度与孕周、BMI的关系（混合效应模型拟合）', fontsize=14)
plt.legend(loc='upper left')
plt.grid(alpha=0.3)
plt.savefig('问题1_拟合曲线.png', dpi=300, bbox_inches='tight')
plt.close()

# 图2：混合效应模型残差分析图（增加正态性检验）
residuals = mixed_result.resid
fitted_vals = mixed_result.fittedvalues
plt.figure(figsize=(12, 6))

# 残差散点图
plt.subplot(1, 2, 1)
plt.scatter(fitted_vals, residuals, alpha=0.6, s=30, c='#2ca02c')
plt.axhline(y=0, color='red', linestyle='--', alpha=0.8)
plt.text(0.05, 0.95, f'残差均值：{np.mean(residuals):.4f}\n残差标准差：{np.std(residuals):.4f}',
         transform=plt.gca().transAxes, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
plt.xlabel('拟合值（Y染色体浓度%）', fontsize=12)
plt.ylabel('残差', fontsize=12)
plt.title('残差 vs 拟合值', fontsize=14)
plt.grid(alpha=0.3)

# 残差正态性检验
plt.subplot(1, 2, 2)
stats.probplot(residuals, plot=plt)
plt.title('残差Q-Q图（正态性检验）', fontsize=14)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('问题1_残差图.png', dpi=300, bbox_inches='tight')
plt.close()

# 输出数据保存
model_data.to_csv('问题1_预处理数据.csv', index=False, encoding='utf-8')

# 打印保存完成提示
print(f"\n 所有输出文件已保存至代码所在目录：{code_dir}")
print(f"   - 预处理数据文件：问题1_预处理数据.csv")
print(f"   - 拟合曲线图表：问题1_拟合曲线.png")
print(f"   - 残差分析图表：问题1_残差图.png")
