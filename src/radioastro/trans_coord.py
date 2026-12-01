import argparse
import sys
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
import os

# ---------------------------------------------------------
# 核心逻辑函数
# ---------------------------------------------------------

def parse_coord_str(c1, c2, frame):
    """
    通用坐标解析函数，返回 Astropy SkyCoord 对象
    """
    frame = frame.lower()
    
    # 简单的 frame 名称标准化
    if frame in ['j2000', 'fk5', 'icrs']:
        frame = 'icrs' # astropy 中推荐使用 icrs 代替 fk5/j2000
    elif frame in ['gal', 'galactic']:
        frame = 'galactic'
    
    # 判断单位: 如果字符串里有冒号(:)或者h/d/m/s，通常是时分秒格式；否则认为是度(deg)
    # 注意：Galactic 坐标通常都是 deg
    is_hms = ':' in str(c1) or 'h' in str(c1)
    
    if frame == 'galactic':
        unit = (u.deg, u.deg)
    else:
        # 赤道坐标系下，如果是 12:30:00 这种格式，RA是 hourangle, Dec 是 deg
        # 如果是 180.5 30.5 这种格式，RA/Dec 都是 deg
        unit = (u.hourangle, u.deg) if is_hms else (u.deg, u.deg)

    try:
        c = SkyCoord(c1, c2, frame=frame, unit=unit)
        return c
    except Exception as e:
        print(f"Error parsing coordinate {c1} {c2} in frame {frame}: {e}")
        return None

def format_output(skycoord, target_format):
    """
    根据目标格式输出字符串
    target_format options: 'all', 'fk5_deg', 'fk5_hms', 'gal_deg'
    """
    if skycoord is None:
        return "Invalid Coordinate"

    gal = skycoord.transform_to('galactic')
    fk5 = skycoord.transform_to('fk5')

    # 预先计算好各种格式
    s_gal_deg = f"{gal.l.deg:.6f} {gal.b.deg:+.6f}"
    s_fk5_deg = f"{fk5.ra.deg:.6f} {fk5.dec.deg:+.6f}"
    s_fk5_hms = f"{fk5.ra.to_string(unit=u.hour, sep=':', pad=True, precision=2)} {fk5.dec.to_string(unit=u.deg, sep=':', pad=True, alwayssign=True, precision=1)}"

    if target_format == 'all':
        return (f"Input Frame: {skycoord.frame.name}\n"
                f"  => Galactic (deg): {s_gal_deg}\n"
                f"  => FK5/J2000(deg): {s_fk5_deg}\n"
                f"  => FK5/J2000(hms): {s_fk5_hms}")
    elif target_format == 'gal_deg':
        return s_gal_deg
    elif target_format == 'fk5_deg':
        return s_fk5_deg
    elif target_format == 'fk5_hms':
        return s_fk5_hms
    else:
        return f"Unknown format: {target_format}"

# ---------------------------------------------------------
# 功能实现
# ---------------------------------------------------------

def handle_single_coord(args):
    """功能 1: 单个坐标转换"""
    c = parse_coord_str(args.c1, args.c2, args.frame)
    if c:
        print("-" * 30)
        print(format_output(c, args.out_fmt))
        print("-" * 30)

def handle_init_template(args):
    """功能 2: 生成模版"""
    filename = args.filename
    if os.path.exists(filename):
        overwrite = input(f"File {filename} already exists. Overwrite? (y/n): ")
        if overwrite.lower() != 'y':
            print("Aborted.")
            return

    # 创建一个示例 DataFrame 并保存
    data = {
        'coord1': ['12:30:00', '180.5', '0.0'],
        'coord2': ['+45:00:00', '45.5', '0.0'],
        'frame':  ['fk5', 'fk5', 'galactic']
    }
    df = pd.DataFrame(data)
    # 使用空格分隔，不写索引
    df.to_csv(filename, sep=',', index=False)
    print(f"Template saved to {filename}")
    print("Format example (CSV):")
    print("coord1,coord2,frame")
    print("12:30:00,+45:00:00,fk5")


def load_coord_file(infile):
    """
    辅助函数：智能读取坐标文件
    尝试处理 CSV、空格分隔、有无表头等情况，统一返回标准 DataFrame
    """
    if not os.path.exists(infile):
        raise FileNotFoundError(f"Input file {infile} not found.")

    df = None
    # 策略 1: 尝试作为标准 CSV 读取
    try:
        df = pd.read_csv(infile)
        # 如果读取成功但没有 'coord1' 列，可能分隔符不对，或者是没有表头
        if 'coord1' not in df.columns:
            # 策略 2: 尝试作为空格/制表符分隔读取
            df = pd.read_csv(infile, sep=r'\s+')
    except:
        pass # 继续尝试策略 3

    # 策略 3: 如果上述都失败，或者读出来列不对，尝试无表头读取
    if df is None or 'coord1' not in df.columns:
        try:
             # 假设前三列是数据
            df = pd.read_csv(infile, header=None, sep=r'\s+')
            # 暂时只取前三列，后面处理重命名
        except Exception as e:
            raise ValueError(f"Failed to read file {infile}. Please check format.") from e

    # 统一列名处理
    cols = df.columns
    if len(cols) < 3:
        # 如果列数不足，可能是读取格式还是有问题，但这里做个兜底
        # 强制将前几列命名，后续逻辑会报错如果数据不够
        new_cols = ['coord1', 'coord2', 'frame'] + list(cols[3:])
        df.columns = new_cols[:len(cols)]
    else:
        # 强制重命名 DataFrame 的前三列为标准名称
        # 这样无论用户原来叫 'RA' 'DEC' 还是 'c1' 'c2'，后续都能处理
        rename_map = {cols[0]: 'coord1', cols[1]: 'coord2', cols[2]: 'frame'}
        df.rename(columns=rename_map, inplace=True)
    
    return df

def batch_convert_coords(infile, outfile=None, out_fmt='all'):
    """
    核心 API 函数：执行批量坐标转换
    
    Parameters:
    -----------
    infile : str
        输入文件路径
    outfile : str, optional
        输出文件路径。如果为 None，则不保存文件。
    out_fmt : str, optional
        输出格式 ('all', 'fk5_deg', 'fk5_hms', 'gal_deg')
        
    Returns:
    --------
    pd.DataFrame
        包含转换结果的 DataFrame
    """
    try:
        # 1. 读取文件
        df = load_coord_file(infile)
        print(f"Processing {len(df)} coordinates from {infile}...")
        
        # 2. 核心转换逻辑
        results = []
        for index, row in df.iterrows():
            # 这里调用了外部定义的 parse_coord_str 和 format_output
            c = parse_coord_str(row['coord1'], row['coord2'], row['frame'])
            res_str = format_output(c, out_fmt)
            results.append(res_str)

        df['converted'] = results
        
        # 3. 保存或返回
        if outfile:
            df.to_csv(outfile, index=False)
            print(f"Results saved to {outfile}")
        
        return df

    except Exception as e:
        print(f"Error in batch conversion: {e}")
        return None

def handle_batch_process(args):
    """
    CLI 包装器：处理命令行参数并调用核心 API
    """
    # 直接调用 Python 函数，将 args 拆解为参数
    df_result = batch_convert_coords(
        infile=args.file, 
        outfile=args.output, 
        out_fmt=args.out_fmt
    )
    
    # CLI 特有的逻辑：如果没有指定输出文件，打印到屏幕
    if args.output is None and df_result is not None:
        print("-" * 40)
        # 仅打印关键列
        print(df_result[['coord1', 'coord2', 'frame', 'converted']].to_string())
        print("-" * 40)
# ---------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------

def cli():
    parser = argparse.ArgumentParser(description="Coordinate Transformation Tool")
    subparsers = parser.add_subparsers(dest='command', help='Available modes')

    # --- Mode 1: Single Coordinate ---
    # 用法: trans_coord single 12:00:00 +41:00:00 fk5 --out_fmt all
    parser_single = subparsers.add_parser('single', help='Convert a single coordinate')
    parser_single.add_argument('c1', type=str, help='Coordinate 1 (RA/L)')
    parser_single.add_argument('c2', type=str, help='Coordinate 2 (DEC/B)')
    parser_single.add_argument('frame', type=str, help='Input frame (fk5/gal)')
    parser_single.add_argument('--out_fmt', type=str, default='all', 
                               choices=['all', 'fk5_deg', 'fk5_hms', 'gal_deg'],
                               help='Output format')

    # --- Mode 2: Init Template ---
    # 用法: trans_coord init --filename coords_list.csv
    parser_init = subparsers.add_parser('init', help='Generate input template')
    parser_init.add_argument('--filename', type=str, default='coords_template.csv', help='Template filename')

    # --- Mode 3: Batch Process ---
    # 用法: trans_coord batch coords_list.csv --out_fmt fk5_hms --output result.csv
    parser_batch = subparsers.add_parser('batch', help='Batch process from file')
    parser_batch.add_argument('file', type=str, help='Input file path')
    parser_batch.add_argument('--out_fmt', type=str, default='all', 
                              choices=['all', 'fk5_deg', 'fk5_hms', 'gal_deg'],
                              help='Output format')
    parser_batch.add_argument('--output', type=str, help='Output file path (optional, prints to stdout if empty)')

    args = parser.parse_args()

    if args.command == 'single':
        handle_single_coord(args)
    elif args.command == 'init':
        handle_init_template(args)
    elif args.command == 'batch':
        handle_batch_process(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    cli()
