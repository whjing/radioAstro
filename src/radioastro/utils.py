import os
from pathlib import Path
from typing import Union
from astropy.io import fits

def ensure_hdu(input_data: Union[str, Path, fits.PrimaryHDU, fits.HDUList]) -> fits.PrimaryHDU:
    """
    智能识别输入格式，统一返回 fits.PrimaryHDU 对象。
    """
    if isinstance(input_data, (str, Path)):
        if not os.path.exists(input_data):
            raise FileNotFoundError(f"找不到文件: {input_data}")
        # 如果是路径，读取并返回第一个 HDU
        with fits.open(input_data) as hdul:
            return hdul[0].copy()
    
    elif isinstance(input_data, fits.HDUList):
        # 如果传入的是 HDUList，默认操作第一个扩展
        return input_data[0]
        
    elif isinstance(input_data, fits.PrimaryHDU) or isinstance(input_data, fits.ImageHDU):
        # 如果已经是 HDU 对象，直接返回
        return input_data
        
    else:
        raise TypeError(f"不支持的输入类型: {type(input_data)}。请传入 FITS 路径、HDUList 或 PrimaryHDU。")
