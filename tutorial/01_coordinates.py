"""从单个位置到批量转换，再准备一份 SkyView 巡天列表。"""
import os
import numpy as np
from _demo import workspace
from radioastro.trans_coord import parse_coord_str, batch_convert_coords
from radioastro.load_skyview import initialize_survey_list
from radioastro.spec_flux import calculate_missing_value

work = workspace("coords")
position = parse_coord_str("12:30:00", "+41:30:00", "icrs")
np.testing.assert_allclose(position.ra.deg, 187.5)
print(position.galactic)

source = work / "coords.csv"
source.write_text("coord1,coord2,frame\n12:30:00,+41:30:00,icrs\n120,5,gal\n")
table = batch_convert_coords(source, work/"converted.csv", out_fmt="gal_deg")
assert len(table) == 2 and "Invalid Coordinate" not in table.converted.values
print(table)

# 频率加倍，流量减半，谱指数应为 -1。
alpha = calculate_missing_value(freq1=1, freq2=2, s1=4, s2=2)
np.testing.assert_allclose(alpha, -1)
os.chdir(work)
initialize_survey_list()
assert (work/"SkyviewFullSurvey.txt").stat().st_size > 0
