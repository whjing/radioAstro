import argparse
import sys
import os
import shutil
import numpy as np
from astropy import units as u
from pathlib import Path

from .log import get_logger
from .trans_coord import parse_coord_str

logger = get_logger("skyload")

# ---------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------

def get_name_suffix(sc, frame):
    """
    根据 SkyCoord 对象和坐标系生成文件名后缀
    例如: J1230+410 或 G120.5+2.5
    """
    frame = frame.lower()
    if 'gal' in frame:
        l_str = f"{sc.l.deg:.1f}"
        b_str = f"{sc.b.deg:+.1f}"
        return f"G{l_str}{b_str}"
    else:
        # 默认为 J2000/FK5/ICRS 格式 (HHMM+DD)
        ra_str = sc.ra.to_string(unit=u.hour, sep='', pad=True, precision=0)[:4]
        dec_str = sc.dec.to_string(unit=u.deg, sep='', pad=True, alwayssign=True, precision=0)[:3]
        return f"J{ra_str}{dec_str}"

def initialize_survey_list():
    """Copy the packaged survey list to the current working directory."""
    source_path = Path(__file__).with_name("resources") / "SkyviewFullSurvey.txt"
    
    dest_path = os.path.join(os.getcwd(), 'SkyviewFullSurvey.txt')

    if not os.path.exists(source_path):
        logger.error(f"Source file not found at: {source_path}")
        logger.error("Check your directory structure.")
        return

    if os.path.exists(dest_path):
        choice = input(f"File '{dest_path}' already exists. Overwrite? (y/n): ")
        if choice.lower() != 'y':
            logger.info("Initialization aborted.")
            return

    try:
        shutil.copy(source_path, dest_path)
        logger.info(f"Initialized survey list from: {source_path}")
    except Exception as e:
        logger.error(f"Failed to copy file: {e}")

def load_from_Skyview(coord1, coord2, coordinates, r_in, Survey_list, outDir=".", max_retries=5):
    from astroquery.skyview import SkyView
    print(f"Loading from SkyView with coordinates: {coord1} {coord2} ({coordinates}), radius={r_in} deg\nUsing survey list: {os.path.abspath(Survey_list)}\nOutput directory: {os.path.abspath(outDir)}")
    
    # 1. 调用 trans_coord 模块进行坐标解析
    # 这将统一处理 "12:30:00", "180.5", "J2000", "Galactic" 等各种情况
    sc = parse_coord_str(coord1, coord2, coordinates)
    
    if sc is None:
        logger.error(f"Failed to parse coordinates: {coord1} {coord2} ({coordinates})")
        return

    # 2. 生成 SkyView 需要的字符串 (Decimal Degrees)
    # SkyView 最好接受 "RA, Dec" 的十进制格式
    if 'gal' in coordinates.lower():
        pos_str = f"{sc.l.deg}, {sc.b.deg}"
        logger.info(f"Parsed Galactic: L={sc.l.deg:.4f}, B={sc.b.deg:.4f}")
    else:
        pos_str = f"{sc.ra.deg}, {sc.dec.deg}"
        logger.info(f"Parsed Equatorial: RA={sc.ra.deg:.4f}, Dec={sc.dec.deg:.4f}")

    # 3. 生成文件名后缀
    name_suffix = get_name_suffix(sc, coordinates)
    
    r_in_deg = r_in * u.deg
    
    # 4. 检查巡天列表
    if not os.path.exists(Survey_list):
        logger.error(f"Survey list '{Survey_list}' not found!")
        logger.error("Try running 'load_skyview --init' first.")
        return

    with open(Survey_list) as f:
        surveys = [line.strip() for line in f if line.strip() and not line.startswith('#')]

    if not os.path.exists(outDir):
        os.makedirs(outDir)

    failed_surveys = surveys.copy()
    retry_count = 0

    while failed_surveys and retry_count < max_retries:
        if retry_count > 0:
            logger.info(f"Retry attempt {retry_count + 1}/{max_retries}")
        
        current_failures = []

        for survey in failed_surveys:
            logger.info(f'Downloading [{survey}]...')
            pixels = int(r_in * 500)

            try:
                # 获取图像
                images = SkyView.get_images(position=pos_str, survey=survey, 
                                            radius=r_in_deg, pixels=pixels, 
                                            coordinates=coordinates)
                
                if not images:
                    raise ValueError("No images returned.")

                hdul = images[0]
                data = np.nan_to_num(hdul[0].data)
                
                # 检查数据是否全零
                if np.all(data == 0):
                    logger.warning(f"Survey {survey} is all zeros. Skipping.")
                    continue 

                # 保存文件
                survey_clean = survey.replace(' ', '-').replace('/', '-')
                outname = f"{name_suffix}_{r_in}_{survey_clean}.fits"
                outFile = os.path.join(outDir, outname)
                
                hdul.writeto(outFile, overwrite=True)
                logger.info(f'Saved: {outFile}')

            except Exception as e:
                logger.error(f"Failed {survey}: {e} \n [ ] Check the env ==py310")
                current_failures.append(survey)

        failed_surveys = current_failures
        retry_count += 1

# ---------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------

def cli():
    parser = argparse.ArgumentParser(description="Load FITS images from SkyView.")
    
    parser.add_argument('--init', action='store_true', 
                        help="Initialize survey list template.")

    # 参数定义
    parser.add_argument("coord1", type=str, nargs='?', help="RA/L")
    parser.add_argument("coord2", type=str, nargs='?', help="Dec/B")
    parser.add_argument("coordinates", type=str, nargs='?', default='J2000', 
                        help="Frame (J2000/Galactic)")
    parser.add_argument("r_in", type=float, nargs='?', default=1.0, 
                        help="Radius in degrees")
    parser.add_argument("Survey_list", type=str, nargs='?', default='SkyviewFullSurvey.txt', 
                        help="Survey list file")
    
    parser.add_argument('-o', '--outDir', type=str, default='.', help="Output directory")

    # ===============================================================
    # 核心修复：手动处理 sys.argv，防止负数坐标被当成 Flag 报错
    # ===============================================================
    import sys
    raw_args = sys.argv[1:]
    clean_args = []
    
    # 定义真正合法的 Flag (你代码里只用了这几个)
    valid_flags = ['-h', '--help', '--init', '-o', '--outDir']
    
    skip_next = False
    for arg in raw_args:
        # 如果上一个参数是 -o，那么这个参数肯定是目录名，直接放行
        if skip_next:
            clean_args.append(arg)
            skip_next = False
            continue
            
        # 如果是 -o 或 --outDir，标记下一个参数要跳过检查
        if arg in ['-o', '--outDir']:
            clean_args.append(arg)
            skip_next = True
            continue
            
        # 如果是其他合法的 flag，直接放行
        if arg in valid_flags:
            clean_args.append(arg)
            continue
            
        # 【关键点】如果参数以 '-' 开头，但不是合法的 Flag，说明它是负坐标
        # 我们给它前面加一个空格，欺骗 argparse 把它当成普通字符串
        if arg.startswith('-'):
            clean_args.append(' ' + arg)
        else:
            clean_args.append(arg)

    # 将清洗后的参数传给 parser
    args = parser.parse_args(clean_args)

    # 逻辑分发
    if args.init:
        initialize_survey_list()
        return

    if not args.coord1 or not args.coord2:
        parser.error("Coordinates are required unless using --init")

    # 注意：传入 args.coord1/coord2 时，Astropy 会自动处理前面的空格，不用担心
    load_from_Skyview(
        args.coord1, args.coord2, args.coordinates,
        args.r_in, args.Survey_list, args.outDir
    )
if __name__ == "__main__":
    cli()
