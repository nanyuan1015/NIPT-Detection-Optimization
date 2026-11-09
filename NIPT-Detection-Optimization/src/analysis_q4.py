import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, accuracy_score
from sklearn.impute import KNNImputer
from imblearn.over_sampling import SMOTE
import warnings
import os

warnings.filterwarnings('ignore')

# -------------------------- 1. 初始化配置与路径处理 --------------------------
# 中文字体设置
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 数据路径（自动获取代码所在目录，避免硬编码）
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(project_root, "data", "input", "source_data.xlsx")
SAVE_PATH = os.path.join(project_root, "results", "question4")

# 创建保存目录
if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH)


GC_NORMAL_RANGE = [0.4, 0.6]  # GC含量正常范围（40%-60%，1-14段）
Z异常阈值 = 3  # 染色体Z值异常参考（|Z|>3，1-14段）
TEST_SIZE = 0.3  # 测试集比例
RANDOM_STATE = 42  # 随机种子（保证复现）

# -------------------------- 2. 数据输入与预处理 --------------------------
# 读取数据并显示实际列名（关键修复：先查看Excel实际列名）
try:
    # 读取Excel文件的女胎检测数据工作表
    excel_data = pd.read_excel(DATA_PATH, sheet_name='女胎检测数据', engine='openpyxl')
    print(f"✅ 成功读取女胎检测数据，原始列名：\n{excel_data.columns.tolist()}")
    
    # 列名映射（根据实际Excel列名调整）
    column_mapping = {
        '孕妇代码': '孕妇代码',
        '孕妇BMI': 'BMI指标',
        '13号染色体的Z值': '13号染色体Z值',
        '18号染色体的Z值': '18号染色体Z值',
        '21号染色体的Z值': '21号染色体Z值',
        'X染色体的Z值': 'X染色体Z值',
        '13号染色体的GC含量': '13号染色体GC含量',
        '18号染色体的GC含量': '18号染色体GC含量',
        '21号染色体的GC含量': '21号染色体GC含量',
        'GC含量': 'GC含量',
        '原始读段数': '原始测序数据的总读段数',
        '唯一比对的读段数': '唯一比对的读段数',
        '被过滤掉读段数的比例': '被过滤掉的读段数的比例',
        '染色体的非整倍体': '染色体非整倍体',
        'X染色体浓度': 'Y染色体浓度'  # 用于筛选女胎
    }
    
    # 筛选并更名列（只保留需要的列）
    available_columns = [col for col in column_mapping.keys() if col in excel_data.columns]
    missing_columns = [col for col in column_mapping.keys() if col not in excel_data.columns]
    
    if missing_columns:
        print(f"⚠️  警告：Excel中缺少以下列，已自动跳过：{missing_columns}")
    
    # 重命名列
    df = excel_data[available_columns].rename(columns={k: v for k, v in column_mapping.items() if k in available_columns})
    
    # 检查关键列是否存在
    critical_columns = ['孕妇代码', '染色体非整倍体']
    for col in critical_columns:
        if col not in df.columns:
            raise ValueError(f"❌ 错误：缺少关键列'{col}'，请检查Excel文件")

except Exception as e:
    print(f"❌ 数据读取失败：{str(e)}")
    print("   请检查附件.xlsx是否在代码同一目录，且包含'女胎检测数据'工作表")
    exit()

# 筛选女胎数据（直接使用女胎检测数据，增加样本数检查）
female_df = df.copy()
print(f"女胎原始样本数：{len(female_df)}")

# 检查样本数量
if len(female_df) == 0:
    print("❌ 错误：女胎数据样本数为0，无法继续分析")
    exit()

# 标签编码（AB列：非空=异常=1，空白=正常=0，1-10段）
female_df['异常标签'] = female_df['染色体非整倍体'].notna().astype(int)
print(f"异常样本数：{female_df['异常标签'].sum()}，正常样本数：{len(female_df)-female_df['异常标签'].sum()}")
print(f"异常样本占比：{female_df['异常标签'].mean():.4f}")

# 缺失值处理（增加样本数检查，避免KNNImputer报错）
fill_cols = [col for col in [
    'BMI指标', '13号染色体Z值', '18号染色体Z值', '21号染色体Z值', 'X染色体Z值',
    '13号染色体GC含量', '18号染色体GC含量', '21号染色体GC含量', 'GC含量',
    '被过滤掉的读段数的比例'
] if col in female_df.columns]

if fill_cols:
    # 检查有效样本数
    valid_samples = female_df[fill_cols].dropna(how='all')
    if len(valid_samples) >= 1:  # KNNImputer至少需要1个样本
        imputer = KNNImputer(n_neighbors=min(5, len(valid_samples)))  # 确保n_neighbors不超过样本数
        female_df[fill_cols] = imputer.fit_transform(female_df[fill_cols])
        print(f"已填充缺失值的列：{fill_cols}")
    else:
        print(f"⚠️  警告：填充列有效样本不足，使用均值填充替代")
        for col in fill_cols:
            female_df[col].fillna(female_df[col].mean(), inplace=True)
else:
    print("没有需要填充缺失值的列")

# 异常值处理（分步处理并检查样本数）
processed_df = female_df.copy()

# 1. Z值异常：剔除|Z|>5（测序失败）
z_cols = [col for col in ['13号染色体Z值', '18号染色体Z值', '21号染色体Z值', 'X染色体Z值'] if col in processed_df.columns]
for col in z_cols:
    before = len(processed_df)
    processed_df = processed_df[(processed_df[col] >= -5) & (processed_df[col] <= 5)]
    print(f"处理{col}异常值：{before} → {len(processed_df)}（剔除{before-len(processed_df)}条）")
    if len(processed_df) == 0:
        print(f"❌ 错误：处理{col}后样本数为0，停止异常值处理")
        break

# 2. GC含量异常：剔除<30%或>70%（测序质量差）
if len(processed_df) > 0:
    gc_cols = [col for col in ['13号染色体GC含量', '18号染色体GC含量', '21号染色体GC含量', 'GC含量'] if col in processed_df.columns]
    for col in gc_cols:
        before = len(processed_df)
        processed_df = processed_df[(processed_df[col] >= 0.3) & (processed_df[col] <= 0.7)]
        print(f"处理{col}异常值：{before} → {len(processed_df)}（剔除{before-len(processed_df)}条）")
        if len(processed_df) == 0:
            print(f"❌ 错误：处理{col}后样本数为0，停止异常值处理")
            break

# 3. 读段数异常：剔除总读段数<1000（无效数据）
if len(processed_df) > 0 and '原始测序数据的总读段数' in processed_df.columns:
    before = len(processed_df)
    processed_df = processed_df[processed_df['原始测序数据的总读段数'] >= 1000]
    print(f"处理总读段数异常值：{before} → {len(processed_df)}（剔除{before-len(processed_df)}条）")

# 最终样本检查
print(f"预处理后女胎样本数：{len(processed_df)}")
if len(processed_df) == 0:
    print("❌ 错误：预处理后无有效样本，请调整异常值处理阈值")
    exit()

print(f"预处理后异常样本占比：{processed_df['异常标签'].mean():.4f}")

# 检查样本量是否足够
if len(processed_df) < 50:
    print("⚠️  警告：有效样本量过少，可能影响模型性能")

# -------------------------- 3. 特征工程（核心步骤） --------------------------
feature_df = processed_df.copy()

# 1. Z值绝对值特征
for col in z_cols:
    if col in feature_df.columns:
        new_col = f"{col.split('染色体')[0]}染色体Z值_abs" if '染色体' in col else f"{col}_abs"
        feature_df[new_col] = feature_df[col].abs()
        print(f"生成特征：{new_col}")

# 2. GC含量特征
valid_gc_cols = [col for col in ['13号染色体GC含量', '18号染色体GC含量', '21号染色体GC含量'] if col in feature_df.columns]
if valid_gc_cols:
    feature_df['GC_avg'] = feature_df[valid_gc_cols].mean(axis=1)
    feature_df['GC_dev'] = abs(feature_df['GC_avg'] - 0.5)  # 偏离均值50%的程度
    feature_df['GC_outrange'] = ((feature_df['GC_avg'] < GC_NORMAL_RANGE[0]) | 
                                (feature_df['GC_avg'] > GC_NORMAL_RANGE[1])).astype(int)
    print("生成GC含量相关特征：GC_avg, GC_dev, GC_outrange")

# 3. 读段质量特征
if '唯一比对的读段数' in feature_df.columns and '原始测序数据的总读段数' in feature_df.columns:
    feature_df['唯一比对比例'] = feature_df['唯一比对的读段数'] / feature_df['原始测序数据的总读段数']
    print("生成特征：唯一比对比例")

if '被过滤掉的读段数的比例' in feature_df.columns:
    feature_df['有效读段比例'] = 1 - feature_df['被过滤掉的读段数的比例']
    print("生成特征：有效读段比例")

# 4. 交互特征
z_abs_cols = [col for col in feature_df.columns if 'Z值_abs' in col]
if 'Z21_abs' in z_abs_cols and 'Z18_abs' in z_abs_cols:
    feature_df['Z21_Z18'] = feature_df['Z21_abs'] * feature_df['Z18_abs']
    print("生成特征：Z21_Z18（交互项）")

if 'Z21_abs' in z_abs_cols and 'BMI指标' in feature_df.columns:
    feature_df['Z21_BMI'] = feature_df['Z21_abs'] * feature_df['BMI指标']
    print("生成特征：Z21_BMI（交互项）")

# 选择最终建模特征
final_feat_candidates = [
    'Z13_abs', 'Z18_abs', 'Z21_abs', 'ZX_abs',  # Z值绝对值
    'GC_avg', 'GC_dev', 'GC_outrange',          # GC含量特征
    '唯一比对比例', '有效读段比例',              # 读段质量特征
    'BMI指标', 'Z21_Z18', 'Z21_BMI'            # 其他特征与交互项
]
final_feat_cols = [col for col in final_feat_candidates if col in feature_df.columns]

# 确保至少有3个特征才能建模
if len(final_feat_cols) < 3:
    print(f"❌ 错误：有效特征不足（仅{len(final_feat_cols)}个），无法建模")
    print(f"   可用特征：{final_feat_cols}")
    exit()

X = feature_df[final_feat_cols].copy()
y = feature_df['异常标签'].copy()

print(f"\n建模特征数：{len(final_feat_cols)}")
print("建模特征列表：", final_feat_cols)

# -------------------------- 4. 参数初始化与样本平衡 --------------------------
# 1. 样本平衡（SMOTE合成异常样本）
try:
    smote = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X, y)
    print(f"SMOTE后样本数：{len(X_res)}，异常样本数：{y_res.sum()}，正常样本数：{len(X_res)-y_res.sum()}")
except Exception as e:
    print(f"⚠️  SMOTE处理失败，使用原始数据：{str(e)}")
    X_res, y_res = X, y

# 2. 数据划分
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_res
)

# 3. 特征标准化
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Stacking集成模型参数
base_models = [
    ('rf', RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)),
    ('svm', SVC(probability=True, kernel='rbf', random_state=RANDOM_STATE)),
    ('xgb', XGBClassifier(n_estimators=100, random_state=RANDOM_STATE, 
                         use_label_encoder=False, eval_metric='logloss'))
]
meta_model = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)

# -------------------------- 5. 模型调用 --------------------------
# 5.1 训练Stacking集成模型
stack_model = StackingClassifier(
    estimators=base_models,
    final_estimator=meta_model,
    cv=5,
    passthrough=False
)
stack_model.fit(X_train_scaled, y_train)

# 5.2 模型预测与评估
y_prob = stack_model.predict_proba(X_test_scaled)[:, 1]
y_pred = stack_model.predict(X_test_scaled)

# 评估指标
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)
conf_mat = confusion_matrix(y_test, y_pred)

# 处理可能的除零错误
sensitivity = conf_mat[1, 1] / (conf_mat[1, 0] + conf_mat[1, 1]) if (conf_mat[1, 0] + conf_mat[1, 1]) > 0 else 0
specificity = conf_mat[0, 0] / (conf_mat[0, 1] + conf_mat[0, 0]) if (conf_mat[0, 1] + conf_mat[0, 0]) > 0 else 0

print("\n=== Stacking集成模型评估结果 ===")
print(f"准确率（Accuracy）：{accuracy:.4f}")
print(f"AUC值：{auc:.4f}")
print(f"灵敏度（召回率）：{sensitivity:.4f}（漏诊率：{1-sensitivity:.4f}）")
print(f"特异度：{specificity:.4f}（误诊率：{1-specificity:.4f}）")
print("混淆矩阵：")
print(conf_mat)

# 5.3 基础模型性能对比
base_perf = []
for name, model in base_models:
    model.fit(X_train_scaled, y_train)
    y_prob_base = model.predict_proba(X_test_scaled)[:, 1]
    acc_base = accuracy_score(y_test, model.predict(X_test_scaled))
    auc_base = roc_auc_score(y_test, y_prob_base)
    base_perf.append({
        '模型': name,
        '准确率': acc_base,
        'AUC': auc_base
    })

base_perf_df = pd.DataFrame(base_perf)
print("\n=== 基础模型性能对比 ===")
print(base_perf_df.round(4))
print(f"Stacking集成模型AUC比最优基础模型高：{auc - base_perf_df['AUC'].max():.4f}")

# 5.4 特征重要性分析
rf_model = base_models[0][1]
rf_model.fit(X_train_scaled, y_train)
feat_importance = pd.DataFrame({
    '特征': final_feat_cols,
    '重要性': rf_model.feature_importances_
}).sort_values('重要性', ascending=False)

print("\n=== 特征重要性排名 ===")
print(feat_importance.round(4))

# 5.5 确定判定规则
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
j_scores = tpr - fpr
best_idx = np.argmax(j_scores) if len(j_scores) > 0 else 0
best_threshold = thresholds[best_idx] if len(thresholds) > 0 else 0.5

print(f"\n=== 女胎异常判定规则 ===")
print(f"1. 核心指标（按重要性排序）：{', '.join(feat_importance['特征'].head(5).tolist())}")
print(f"2. 判定流程：")
print(f"   a. 提取孕妇上述特征，标准化后输入Stacking集成模型；")
print(f"   b. 模型输出异常概率P，若P ≥ {best_threshold:.4f}，判定为异常；否则为正常；")

# -------------------------- 6. 结果输出与可视化 --------------------------
# 可视化1：ROC曲线（同时保存PNG和SVG格式）
plt.figure(figsize=(10, 6))
for name, model in base_models:
    y_prob_base = model.predict_proba(X_test_scaled)[:, 1]
    fpr_base, tpr_base, _ = roc_curve(y_test, y_prob_base)
    auc_base = roc_auc_score(y_test, y_prob_base)
    plt.plot(fpr_base, tpr_base, label=f'{name} (AUC={auc_base:.4f})', alpha=0.7)

plt.plot(fpr, tpr, label=f'Stacking (AUC={auc:.4f})', linewidth=2, color='red')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='随机猜测')
if len(fpr) > 0 and len(tpr) > 0:
    plt.scatter(fpr[best_idx], tpr[best_idx], color='red', s=100, label=f'最优阈值={best_threshold:.4f}')

plt.xlabel('假阳性率（误诊率）', fontsize=12)
plt.ylabel('真阳性率（灵敏度）', fontsize=12)
plt.title('女胎异常判定模型ROC曲线', fontsize=14)
plt.legend()
plt.grid(alpha=0.3)
# 保存PNG
plt.savefig(os.path.join(SAVE_PATH, "问题4_ROC曲线.png"), dpi=300, bbox_inches='tight')
# 保存SVG（新增）
plt.savefig(os.path.join(SAVE_PATH, "问题4_ROC曲线.svg"), format='svg', bbox_inches='tight')
plt.close()

# 可视化2：特征重要性（同时保存PNG和SVG格式）
plt.figure(figsize=(12, 6))
sns.barplot(x='重要性', y='特征', data=feat_importance)
plt.xlabel('特征重要性', fontsize=12)
plt.ylabel('特征名称', fontsize=12)
plt.title('女胎异常判定特征重要性', fontsize=14)
plt.grid(alpha=0.3, axis='x')
# 保存PNG
plt.savefig(os.path.join(SAVE_PATH, "问题4_特征重要性.png"), dpi=300, bbox_inches='tight')
# 保存SVG（新增）
plt.savefig(os.path.join(SAVE_PATH, "问题4_特征重要性.svg"), format='svg', bbox_inches='tight')
plt.close()

# 可视化3：混淆矩阵热力图（同时保存PNG和SVG格式）
plt.figure(figsize=(8, 6))
sns.heatmap(conf_mat, annot=True, fmt='d', cmap='Blues', cbar=False,
            xticklabels=['正常', '异常'], yticklabels=['正常', '异常'])
plt.xlabel('预测标签', fontsize=12)
plt.ylabel('真实标签', fontsize=12)
plt.title('Stacking模型混淆矩阵', fontsize=14)
# 保存PNG
plt.savefig(os.path.join(SAVE_PATH, "问题4_混淆矩阵.png"), dpi=300, bbox_inches='tight')
# 保存SVG（新增）
plt.savefig(os.path.join(SAVE_PATH, "问题4_混淆矩阵.svg"), format='svg', bbox_inches='tight')
plt.close()

# 保存结果数据
eval_result = pd.DataFrame({
    '模型': ['Stacking'] + base_perf_df['模型'].tolist(),
    '准确率': [accuracy] + base_perf_df['准确率'].tolist(),
    'AUC': [auc] + base_perf_df['AUC'].tolist(),
    '灵敏度': [sensitivity] + [None]*len(base_perf_df),
    '特异度': [specificity] + [None]*len(base_perf_df)
})
eval_result.to_csv(os.path.join(SAVE_PATH, "问题4_模型评估结果.csv"), index=False, encoding='utf-8-sig')

feat_importance.to_csv(os.path.join(SAVE_PATH, "问题4_特征重要性.csv"), index=False, encoding='utf-8-sig')

with open(os.path.join(SAVE_PATH, "问题4_判定规则.txt"), 'w', encoding='utf-8') as f:
    f.write("女胎染色体异常判定规则（基于Stacking集成模型）\n")
    f.write(f"1. 核心指标（按重要性排序）：{', '.join(feat_importance['特征'].head(5).tolist())}\n")
    f.write(f"2. 最优判定阈值：异常概率P ≥ {best_threshold:.4f}\n")
    f.write(f"3. 模型性能：准确率={accuracy:.4f}，AUC={auc:.4f}，灵敏度={sensitivity:.4f}，特异度={specificity:.4f}\n")

print(f"\n所有结果已保存至：{SAVE_PATH}")
print(f"包含文件：PNG图片 ×3、SVG图片 ×3、评估结果CSV、特征重要性CSV、判定规则TXT")
