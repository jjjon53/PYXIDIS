"""
pyxidis/features.py — 분자 특성(피처) 생성 파이프라인
=====================================================
SMILES 문자열로부터 머신러닝 모델 학습에 사용되는 분자 특성들을 계산합니다.

제공 함수:
  standardize_smiles()        → SMILES 정규화 (정리 + 최대 단편 선택 + 중성화)
  calculate_morgan_fingerprints() → Morgan(ECFP4) 지문 계산 (구조적 유사성)
  calculate_mordred_descriptors() → Mordred 기술자 계산 (2D 물리화학적 성질 1800+개)
  generate_features()         → 전체 파이프라인 (표준화 → Morgan → Mordred → 병합)

특성 설명:
  - Morgan Fingerprint (2048비트, radius=2): 원자 주변 환경을 해싱한 비트 벡터
    → 구조적 유사성 포착에 강점 (ECFP4 방식)
  - Mordred 기술자 (1800+개): 분자량, 전하, 링 수, 표면적 등 2D 기술자
    → 물리화학적 성질, 흡수/분포 예측에 강점

⚠️ dimorphite-dl(pH 7.4 프로토네이션)는 현재 주석 처리됨.
   향후 활성화 시 추가 설치 필요: pip install dimorphite-dl
"""

import pandas as pd
print("DEBUG: LOADING LOCAL FEATURES.PY")
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize
# dimorphite_dl 2.x API
# from dimorphite_dl import protonate_smiles
from mordred import Calculator, descriptors
from tqdm import tqdm

def standardize_smiles(smiles):
    """
    SMILES 문자열을 표준화합니다.

    처리 단계:
      1. Cleanup: RDKit 표준 정리 (원자가 수정 등)
      2. FragmentParent: 여러 단편 중 가장 큰 모 구조 선택 (염 제거)
      3. Uncharge: 전하 중성화
      (4. pH 7.4 프로토네이션: dimorphite-dl 의존성으로 현재 비활성화)

    Args:
        smiles: 원본 SMILES 문자열 (None/비문자열 처리됨)

    Returns:
        str | None: 표준화된 SMILES, 파싱 실패 시 None
    """
    if smiles is None:
        return None
    if not isinstance(smiles, str):
        try:
            smiles = str(smiles)
        except:
            return None
            
    # Check for "nan" string which astype(str) produces for NaNs
    if smiles.lower() == "nan":
        return None

    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        # Cleanup
        clean_mol = rdMolStandardize.Cleanup(mol)
        
        # Get parent fragment
        parent_clean_mol = rdMolStandardize.FragmentParent(clean_mol)
        
        # Uncharge
        uncharger = rdMolStandardize.Uncharger()
        uncharged_parent_clean_mol = uncharger.uncharge(parent_clean_mol)
        
        # Protonate at pH 7.4
        # Modern 2.x API
        # from dimorphite_dl import protonate_smiles
        # smiles_in = Chem.MolToSmiles(uncharged_parent_clean_mol)
        # try:
        #     protonated_smiles_list = protonate_smiles(smiles_in, ph_min=7.4, ph_max=7.4, precision=1.0)
        #     if len(protonated_smiles_list) > 0:
        #         return protonated_smiles_list[0]
        # except:
        #     pass
            
        return Chem.MolToSmiles(uncharged_parent_clean_mol)
            
    except Exception as e:
        print(f"Error standardizing {smiles}: {e}")
        return None

def calculate_morgan_fingerprints(smiles_list, radius=2, nBits=2048):
    """
    SMILES 목록에서 Morgan(ECFP4) 지문을 계산합니다.

    Morgan 지문은 원자 주변 반경(radius) 내의 부분구조를 해시로 인코딩합니다.
    radius=2는 ECFP4(Extended Connectivity Fingerprint, 직경 4)에 해당합니다.

    Args:
        smiles_list: SMILES 문자열 목록
        radius: Morgan 알고리즘 반경 (기본값: 2 = ECFP4)
        nBits: 비트벡터 길이 (기본값: 2048)

    Returns:
        pd.DataFrame: 형태 (n_molecules, nBits), 열 이름: Mfp0, Mfp1, ..., Mfp{nBits-1}
    """
    mols = []
    for s in smiles_list:
        try:
            if not isinstance(s, str):
                s = str(s)
            mols.append(Chem.MolFromSmiles(s))
        except:
            mols.append(None)

    fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nBits) if m else np.zeros(nBits) for m in mols]
    
    fps_array = []
    for fp in fps:
        arr = np.zeros((1,))
        try:
            from rdkit.DataStructs import ConvertToNumpyArray
            ConvertToNumpyArray(fp, arr)
            fps_array.append(arr)
        except:
             # Fallback for empty/zeros
             fps_array.append(np.zeros(nBits))

    df = pd.DataFrame(fps_array, columns=[f"Mfp{i}" for i in range(nBits)])
    return df

def calculate_mordred_descriptors(smiles_list):
    """
    SMILES 목록에서 Mordred 2D 분자 기술자를 계산합니다.

    Mordred는 1800개 이상의 2D 분자 기술자를 계산합니다.
    (분자량, 위상 지수, 전자적 성질, 링 수, 표면적 등)

    계산은 멀티프로세싱(nproc=-1)으로 CPU 코어를 최대 활용합니다.
    실패한 SMILES는 None으로 처리되어 결과에서 제외됩니다.

    Args:
        smiles_list: 표준화된 SMILES 문자열 목록

    Returns:
        pd.DataFrame: 형태 (n_valid_molecules, n_descriptors), 수치형 컬럼만 포함
    """
    calc = Calculator(descriptors, ignore_3D=True)
    mols = []
    for s in smiles_list:
        try:
            if not isinstance(s, str):
                s = str(s)
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                raise ValueError("Invalid SMILES")
            mols.append(mol)
        except:
            # We must handle failed mols by ensuring they result in a row of NaNs or are handled by batch
            # But here we append None and check later?
            # calc(mol) fails if mol is None.
            # So we create a dummy None mol or handle index alignment.
            # Best is to append None and handle in loop.
            mols.append(None)
    
    print("  Computing Mordred descriptors (multiprocessing, nproc=-1)...")
    
    # Filter valid molecules (standardized should be valid)
    mols = [m for m in mols if m is not None]
    
    if not mols:
        return pd.DataFrame()
        
    try:
        # Use multiprocessing
        # quiet=False shows progress bar if tqdm installed
        df = calc.pandas(mols, nproc=-1, quiet=False)
        
        # Ensure numeric types
        df = df.apply(pd.to_numeric, errors='coerce')
        return df
        
    except Exception as e:
        print(f"  Error in Mordred multiprocessing: {e}")
        return pd.DataFrame()

def generate_features(smiles_list):
    """
    전체 특성 생성 파이프라인을 실행합니다.

    처리 순서:
      1. SMILES 표준화 (standardize_smiles)
      2. 유효한 SMILES만 필터링
      3. Morgan Fingerprint 계산
      4. Mordred Descriptor 계산
      5. Morgan + Mordred 결합 (pd.concat), smiles_r 열 추가

    Args:
        smiles_list: 원본 SMILES 문자열 목록 (표준화 전)

    Returns:
        pd.DataFrame | None: 특성 데이터프레임 (유효 분자만 포함).
                             유효한 SMILES가 없으면 None 반환.
    Note:
        결과 인덱스는 입력 목록과 다를 수 있습니다 (유효 SMILES만 포함).
    """
    # 1. Standardize
    std_smiles = [standardize_smiles(s) for s in smiles_list]
    
    # Store indices of valid ones to know where they came from?
    # Actually, we should return a DataFrame aligned with input smiles_list?
    # But usually we filter out bad ones.
    
    valid_indices = [i for i, s in enumerate(std_smiles) if s is not None]
    valid_smiles = [std_smiles[i] for i in valid_indices]
    
    if not valid_smiles:
        return None
    
    # 2. Morgan
    print("Calculating Morgan Fingerprints...")
    df_morgan = calculate_morgan_fingerprints(valid_smiles)
    
    # 3. Mordred
    print("Calculating Mordred Descriptors...")
    df_mordred = calculate_mordred_descriptors(valid_smiles)
    
    # 4. Merge
    df_morgan.reset_index(drop=True, inplace=True)
    df_mordred.reset_index(drop=True, inplace=True)
    
    combined = pd.concat([df_mordred, df_morgan], axis=1)
    
    # Add SMILES column for reference
    combined['smiles_r'] = valid_smiles
    
    return combined
