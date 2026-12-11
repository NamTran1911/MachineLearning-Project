# TÓM TẮT DỮ LIỆU DỰ ÁN (AMES HOUSING DATASET)

## 1. Cấu trúc các file trong thư mục `data/`

- `train.csv`: **1,460 dòng × 81 cột** (`Id` từ `1` đến `1460`, gồm 79 features + biến mục tiêu `SalePrice`).
- `test.csv`: **1,459 dòng × 80 cột** (`Id` từ `1461` đến `2919`, cùng 79 features, không có `SalePrice`).
- `sample_submission.csv`: **1,459 dòng × 2 cột** (`Id,SalePrice`).
- **Lưu ý lệch tên cột so với `data_description.txt`:** File CSV thực tế dùng tên **`BedroomAbvGr`** và **`KitchenAbvGr`** (không phải `Bedroom` và `Kitchen`).

## 2. Biến mục tiêu (`SalePrice`)

- Kiểu dữ liệu: `int64` (đơn vị: USD).
- Thống kê trên tập train: Min = `34,900` | Median (50%) = `163,000` | Mean = `180,921.20` | Max = `755,000` | Std = `79,442.50`.
- Độ lệch (Skewness) = **`1.88`** (lệch phải mạnh, nên cân nhắc biến đổi `np.log1p(SalePrice)` khi huấn luyện).

## 3. Phân nhóm 79 Features

### A. Nhóm biến số (37 cột: 34 `int64`, 3 `float64`)

- **Diện tích & Giá trị liên tục (19 cột):** `LotFrontage` (`float64`), `LotArea`, `MasVnrArea` (`float64`), `BsmtFinSF1`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF`, `1stFlrSF`, `2ndFlrSF`, `LowQualFinSF`, `GrLivArea`, `GarageArea`, `WoodDeckSF`, `OpenPorchSF`, `EnclosedPorch`, `3SsnPorch`, `ScreenPorch`, `PoolArea`, `MiscVal`.
- **Số đếm, Năm & Điểm đánh giá (18 cột):** `MSSubClass` (mã loại nhà 20–190, bản chất là categorical), `OverallQual` (1–10), `OverallCond` (1–10), `YearBuilt`, `YearRemodAdd`, `BsmtFullBath`, `BsmtHalfBath`, `FullBath`, `HalfBath`, `BedroomAbvGr`, `KitchenAbvGr`, `TotRmsAbvGrd`, `Fireplaces`, `GarageYrBlt` (`float64`), `GarageCars`, `MoSold` (1–12), `YrSold` (2006–2010), `Id`.

### B. Nhóm biến phân loại (43 cột `object`)

- **Biến thứ bậc (Ordinal):**
  - Thang chất lượng `Ex > Gd > TA > Fa > Po` (và `NA` = không có): `ExterQual`, `ExterCond`, `BsmtQual`, `BsmtCond`, `HeatingQC`, `KitchenQual`, `FireplaceQu`, `GarageQual`, `GarageCond`, `PoolQC`.
  - Thang đặc thù khác: `BsmtExposure` (`Gd > Av > Mn > No > NA`), `BsmtFinType1` & `BsmtFinType2` (`GLQ > ALQ > BLQ > Rec > LwQ > Unf > NA`), `GarageFinish` (`Fin > RFn > Unf > NA`), `LotShape` (`Reg > IR1 > IR2 > IR3`), `LandSlope` (`Gtl > Mod > Sev`), `Functional` (`Typ > Min1 > Min2 > Mod > Maj1 > Maj2 > Sev > Sal`), `PavedDrive` (`Y > P > N`), `Fence` (`GdPrv > MnPrv > GdWo > MnWw > NA`).
- **Biến danh định (Nominal):** `MSZoning`, `Street`, `Alley`, `LandContour`, `Utilities`, `LotConfig`, `Neighborhood` (25 khu vực), `Condition1`, `Condition2`, `BldgType`, `HouseStyle`, `RoofStyle`, `RoofMatl`, `Exterior1st`, `Exterior2nd`, `MasVnrType`, `Foundation`, `Heating`, `CentralAir` (`Y`/`N`), `Electrical`, `GarageType`, `MiscFeature`, `SaleType`, `SaleCondition`.

## 4. Quy tắc xử lý Missing Values (`NaN`)

1. **Nhóm `NaN` mang nghĩa "Không có tiện ích" (Fill `"None"`, không phải dữ liệu lỗi):**
   `PoolQC`, `MiscFeature`, `Alley`, `Fence`, `MasVnrType`, `FireplaceQu`, `GarageType`, `GarageFinish`, `GarageQual`, `GarageCond`, `BsmtQual`, `BsmtCond`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinType2`.
2. **Nhóm `NaN` thiếu thực sự cần Impute:**
   - **Trên `train.csv`:** `LotFrontage` (259), `GarageYrBlt` (81 - do nhà không có garage), `MasVnrArea` (8), `Electrical` (1).
   - **Trên `test.csv`:** `LotFrontage` (227), `GarageYrBlt` (78), `MasVnrArea` (15), `MSZoning` (4), `Utilities` (2), `BsmtFullBath` (2), `BsmtHalfBath` (2), `Functional` (2), `Exterior1st` (1), `Exterior2nd` (1), `BsmtFinSF1` (1), `BsmtFinSF2` (1), `BsmtUnfSF` (1), `TotalBsmtSF` (1), `KitchenQual` (1), `GarageCars` (1), `GarageArea` (1), `SaleType` (1).

## 5. Dữ liệu mẫu thực tế (CSV)

### `train.csv` (3 dòng đầu)

```csv
Id,MSSubClass,MSZoning,LotFrontage,LotArea,Street,Alley,LotShape,LandContour,Utilities,LotConfig,LandSlope,Neighborhood,Condition1,Condition2,BldgType,HouseStyle,OverallQual,OverallCond,YearBuilt,YearRemodAdd,RoofStyle,RoofMatl,Exterior1st,Exterior2nd,MasVnrType,MasVnrArea,ExterQual,ExterCond,Foundation,BsmtQual,BsmtCond,BsmtExposure,BsmtFinType1,BsmtFinSF1,BsmtFinType2,BsmtFinSF2,BsmtUnfSF,TotalBsmtSF,Heating,HeatingQC,CentralAir,Electrical,1stFlrSF,2ndFlrSF,LowQualFinSF,GrLivArea,BsmtFullBath,BsmtHalfBath,FullBath,HalfBath,BedroomAbvGr,KitchenAbvGr,KitchenQual,TotRmsAbvGrd,Functional,Fireplaces,FireplaceQu,GarageType,GarageYrBlt,GarageFinish,GarageCars,GarageArea,GarageQual,GarageCond,PavedDrive,WoodDeckSF,OpenPorchSF,EnclosedPorch,3SsnPorch,ScreenPorch,PoolArea,PoolQC,Fence,MiscFeature,MiscVal,MoSold,YrSold,SaleType,SaleCondition,SalePrice
1,60,RL,65.0,8450,Pave,,Reg,Lvl,AllPub,Inside,Gtl,CollgCr,Norm,Norm,1Fam,2Story,7,5,2003,2003,Gable,CompShg,VinylSd,VinylSd,BrkFace,196.0,Gd,TA,PConc,Gd,TA,No,GLQ,706,Unf,0,150,856,GasA,Ex,Y,SBrkr,856,854,0,1710,1,0,2,1,3,1,Gd,8,Typ,0,,Attchd,2003.0,RFn,2,548,TA,TA,Y,0,61,0,0,0,0,,,,0,2,2008,WD,Normal,208500
2,20,RL,80.0,9600,Pave,,Reg,Lvl,AllPub,FR2,Gtl,Veenker,Feedr,Norm,1Fam,1Story,6,8,1976,1976,Gable,CompShg,MetalSd,MetalSd,,0.0,TA,TA,CBlock,Gd,TA,Gd,ALQ,978,Unf,0,284,1262,GasA,Ex,Y,SBrkr,1262,0,0,1262,0,1,2,0,3,1,TA,6,Typ,1,TA,Attchd,1976.0,RFn,2,460,TA,TA,Y,298,0,0,0,0,0,,,,0,5,2007,WD,Normal,181500
3,60,RL,68.0,11250,Pave,,IR1,Lvl,AllPub,Inside,Gtl,CollgCr,Norm,Norm,1Fam,2Story,7,5,2001,2002,Gable,CompShg,VinylSd,VinylSd,BrkFace,162.0,Gd,TA,PConc,Gd,TA,Mn,GLQ,486,Unf,0,434,920,GasA,Ex,Y,SBrkr,920,866,0,1786,1,0,2,1,3,1,Gd,6,Typ,1,TA,Attchd,2001.0,RFn,2,608,TA,TA,Y,0,42,0,0,0,0,,,,0,9,2008,WD,Normal,223500
```

### `test.csv` (2 dòng đầu)

```csv
Id,MSSubClass,MSZoning,LotFrontage,LotArea,Street,Alley,LotShape,LandContour,Utilities,LotConfig,LandSlope,Neighborhood,Condition1,Condition2,BldgType,HouseStyle,OverallQual,OverallCond,YearBuilt,YearRemodAdd,RoofStyle,RoofMatl,Exterior1st,Exterior2nd,MasVnrType,MasVnrArea,ExterQual,ExterCond,Foundation,BsmtQual,BsmtCond,BsmtExposure,BsmtFinType1,BsmtFinSF1,BsmtFinType2,BsmtFinSF2,BsmtUnfSF,TotalBsmtSF,Heating,HeatingQC,CentralAir,Electrical,1stFlrSF,2ndFlrSF,LowQualFinSF,GrLivArea,BsmtFullBath,BsmtHalfBath,FullBath,HalfBath,BedroomAbvGr,KitchenAbvGr,KitchenQual,TotRmsAbvGrd,Functional,Fireplaces,FireplaceQu,GarageType,GarageYrBlt,GarageFinish,GarageCars,GarageArea,GarageQual,GarageCond,PavedDrive,WoodDeckSF,OpenPorchSF,EnclosedPorch,3SsnPorch,ScreenPorch,PoolArea,PoolQC,Fence,MiscFeature,MiscVal,MoSold,YrSold,SaleType,SaleCondition
1461,20,RH,80.0,11622,Pave,,Reg,Lvl,AllPub,Inside,Gtl,NAmes,Feedr,Norm,1Fam,1Story,5,6,1961,1961,Gable,CompShg,VinylSd,VinylSd,,0.0,TA,TA,CBlock,TA,TA,No,Rec,468.0,LwQ,144.0,270.0,882.0,GasA,TA,Y,SBrkr,896,0,0,896,0.0,0.0,1,0,2,1,TA,5,Typ,0,,Attchd,1961.0,Unf,1.0,730.0,TA,TA,Y,140,0,0,0,120,0,,MnPrv,,0,6,2010,WD,Normal
1462,20,RL,81.0,14267,Pave,,IR1,Lvl,AllPub,Corner,Gtl,NAmes,Norm,Norm,1Fam,1Story,6,6,1958,1958,Hip,CompShg,Wd Sdng,Wd Sdng,BrkFace,108.0,TA,TA,CBlock,TA,TA,No,ALQ,923.0,Unf,0.0,406.0,1329.0,GasA,TA,Y,SBrkr,1329,0,0,1329,0.0,0.0,1,1,3,1,Gd,6,Typ,0,,Attchd,1958.0,Unf,1.0,312.0,TA,TA,Y,393,36,0,0,0,0,,,Gar2,12500,6,2010,WD,Normal
```

### `sample_submission.csv` (3 dòng đầu)

```csv
Id,SalePrice
1461,169277.052498
1462,187758.393989
1463,183583.683570
```
