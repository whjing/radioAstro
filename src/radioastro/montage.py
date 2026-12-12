#%%
import argparse
import os
import sys
import shutil
from glob import glob



def run_mosaic(input_files, output_base, workdir="temp_montage", keep_temp=False):
    """
    执行 Montage 拼接的核心逻辑。
    
    参数:
    - input_files: 需要拼接的 FITS 文件绝对路径列表
    - output_base: 输出文件的前缀（绝对路径或相对路径）
    - workdir: 临时工作目录的路径
    - keep_temp: 是否在结束后保留临时工作目录
    """
    if not input_files:
        print("Error: 没有找到任何 FITS 文件，请检查路径。")
        sys.exit(1)

    try:
        from MontagePy.main import (mAdd, mBgExec, mBgModel, mDiffExec, mFitExec,
                                    mImgtbl, mMakeHdr, mOverlaps, mProjExec)
    except ModuleNotFoundError as exc:
        raise SystemExit("Install the mosaic extra: pip install 'radioastro[mosaic]'") from exc

    print(f"找到 {len(input_files)} 个 FITS 文件，开始准备拼接...")

    # 1. 设置输出路径 (绝对路径)
    out_base = os.path.abspath(output_base)
    fits_mos = f"{out_base}_mosaic.fits"
    fits_mos_cor = f"{out_base}_mosaic_corrected.fits"

    workdir = os.path.abspath(workdir)
    home = os.getcwd()

    print(f"初始目录: {home}")
    print(f"工作目录: {workdir}")

    # 2. 清理并初始化工作目录
    os.makedirs(workdir, exist_ok=False)
    
    os.makedirs(os.path.join(workdir, "raw"))
    os.makedirs(os.path.join(workdir, "projected"))
    os.makedirs(os.path.join(workdir, "diffs"))
    os.makedirs(os.path.join(workdir, "corrected"))

    # 拷贝原始 FITS 到 raw 文件夹
    for fits in input_files:
        shutil.copy(fits, os.path.join(workdir, "raw"))

    # 切换到工作目录执行 Montage
    os.chdir(workdir)

    try:
        # === 拼接主流程 ===
        print("--- 步骤 1: 扫描原始图像 ---")
        rtn = mImgtbl("raw", "rimages.tbl")
        print("mImgtbl (raw):       " + str(rtn))

        print("--- 步骤 2: 生成目标头文件 ---")
        rtn = mMakeHdr("rimages.tbl", "region.hdr")
        print("mMakeHdr:            " + str(rtn))

        print("--- 步骤 3: 投影图像 ---")
        rtn = mProjExec("raw", "rimages.tbl", "region.hdr", projdir="projected", quickMode=True)
        print("mProjExec:           " + str(rtn))

        rtn = mImgtbl("projected", "pimages.tbl")
        print("mImgtbl (projected): " + str(rtn))

        print("--- 步骤 4: 生成未校准的拼接图 ---")
        rtn = mAdd("projected", "pimages.tbl", "region.hdr", "mosaic.fits")
        print("mAdd (uncorrected):  " + str(rtn))
        shutil.copy("mosaic.fits", fits_mos)
        print(f"已保存未校准拼接图至: {fits_mos}")

        print("--- 步骤 5: 计算背景重叠与校准 ---")
        rtn = mOverlaps("pimages.tbl", "diffs.tbl")
        print("mOverlaps:           " + str(rtn))

        # Separate calls avoid the inconsistent archive argument in MontagePy 2.2.
        rtn = mDiffExec("projected", "diffs.tbl", "region.hdr", diffdir="diffs")
        print("mDiffExec:           " + str(rtn))
        rtn = mFitExec("diffs.tbl", "fits.tbl", diffdir="diffs")
        print("mFitExec:            " + str(rtn))

        rtn = mBgModel("pimages.tbl", "fits.tbl", "corrections.tbl", gap_dir="")
        print("mBgModel:            " + str(rtn))

        rtn = mBgExec("projected", "pimages.tbl", "corrections.tbl", "corrected")
        print("mBgExec:             " + str(rtn))

        rtn = mImgtbl("corrected", "cimages.tbl")
        print("mImgtbl (corrected): " + str(rtn))

        print("--- 步骤 6: 生成背景校准后的拼接图 ---")
        rtn = mAdd("corrected", "cimages.tbl", "region.hdr", "mosaic_corr.fits")
        print("mAdd (corrected):    " + str(rtn))
        shutil.copy("mosaic_corr.fits", fits_mos_cor)
        print(f"已保存校准拼接图至: {fits_mos_cor}")

    finally:
        # === 结尾清理 ===
        os.chdir(home) # 确保无论如何都切回原来的目录
        
        if not keep_temp:
            print(f"清理临时工作目录: {workdir} ...")
            shutil.rmtree(workdir)
        else:
            print(f"已保留临时工作目录: {workdir}")

    print("\n拼接任务完成！")


# ==========================================
# 命令行接口 (CLI) 
# ==========================================
def cli():
    """
    命令行入口点，负责解析终端输入的参数并调用核心处理逻辑
    """
    parser = argparse.ArgumentParser(description="Montage mosaic command-line tool (FITS 图像拼接工具)")
    
    # 接收一个或多个文件，支持传入通配符（如 *.fits）
    parser.add_argument('files', nargs='+', help="需要拼接的FITS文件列表或通配符 (例如: 'data/*.fits')")
    
    # 指定输出文件的前缀
    parser.add_argument('-o', '--output', type=str, required=True, 
                        help="输出文件的前缀名或路径 (例如输入 'my_band'，将生成 'my_band_mosaic.fits')")
    
    # 临时工作目录，默认当前目录下的 temp_montage
    parser.add_argument('-w', '--workdir', type=str, default="temp_montage", 
                        help="临时工作目录名称 (默认: temp_montage)")
    
    # 是否保留临时工作目录
    parser.add_argument('-k', '--keep', action='store_true', 
                        help="拼接完成后是否保留临时工作目录 (不加此参数则自动清理)")

    args = parser.parse_args()

    # 解析和验证输入文件 (处理引号引起来的通配符)
    parsed_files = []
    for f in args.files:
        expanded = glob(f)
        if expanded:
            parsed_files.extend(expanded)
        elif os.path.isfile(f):
            parsed_files.append(f)
            
    # 转为绝对路径传递给核心函数
    parsed_files = [os.path.abspath(f) for f in parsed_files]

    # 调用核心业务函数
    run_mosaic(
        input_files=parsed_files, 
        output_base=args.output, 
        workdir=args.workdir, 
        keep_temp=args.keep
    )

if __name__ == "__main__":
    cli()
