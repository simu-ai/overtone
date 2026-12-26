"""Loading GWOSC strain data, cached in <repo>/data."""
from pathlib import Path
import urllib.request

import numpy as np
from gwpy.timeseries import TimeSeries

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

#: merger GPS times (GWTC), hardcoded so nothing depends on the GWOSC event API
EVENTS = {
    "GW150914": 1126259462.4,
    "GW151226": 1135136350.6,
    "GW170104": 1167559936.6,
    "GW170814": 1186741861.5,
    "GW190412": 1239082262.1,
    "GW190521": 1242442967.4,
    # batch 2026-12-25 (GWTC-2.1 / GWTC-3 confident BBH, H1 and L1, network SNR >~ 10; GWOSC event API GPS). Left out:
    # glitch-subtracted data in the LVK analysis (GW190413_134308, GW190503_185404, GW190513_205428, GW190701_203306,
    # GW190924_021846, GW191109_010717, GW200129_065458), H1 or L1 not observing, SNR < 10 (but GW151012), BNS/NSBH
    "GW151012": 1128678900.4,
    "GW170729": 1185389807.3,
    "GW170809": 1186302519.8,
    "GW170818": 1187058327.1,
    "GW170823": 1187529256.5,
    "GW190408_181802": 1238782700.2,
    "GW190421_213856": 1239917954.2,
    "GW190512_180714": 1241719652.4,
    "GW190517_055101": 1242107479.8,
    "GW190519_153544": 1242315362.3,
    "GW190521_074359": 1242459857.4,
    "GW190602_175927": 1243533585.0,
    "GW190706_222641": 1246487219.3,
    "GW190707_093326": 1246527224.1,
    "GW190720_000836": 1247616534.7,
    "GW190727_060333": 1248242631.9,
    "GW190728_064510": 1248331528.5,
    "GW190828_063405": 1251009263.7,
    "GW190828_065509": 1251010527.8,
    "GW190915_235702": 1252627040.6,
    "GW191129_134029": 1259070047.1,
    "GW191204_171526": 1259514944.0,
    "GW191215_223052": 1260484270.3,
    "GW191222_033537": 1261020955.1,
    "GW191230_180458": 1261764316.4,
    "GW200128_022011": 1264213229.9,
    "GW200202_154313": 1264693411.5,
    "GW200208_130117": 1265202095.9,
    "GW200219_094415": 1266140673.1,
    "GW200224_222234": 1266618172.4,
    "GW200225_060421": 1266645879.3,
    "GW200311_115853": 1267963151.3,
    "GW200316_215756": 1268431094.1,
    # batch2 2026-12-26 (GWTC-2.1/3 confident BBH at network SNR 8-10, GWTC-4.0 O4a BBH with an XPHM PE analysis)
    "GW190413_052954": 1239168612.5,
    "GW190426_190642": 1240340820.6,
    "GW190514_065416": 1241852074.8,
    "GW190527_092055": 1242984073.7,
    "GW190725_174728": 1248112066.4,
    "GW190731_140936": 1248617394.6,
    "GW190805_211137": 1249074715.3,
    "GW190916_200658": 1252699636.9,
    "GW190926_050336": 1253509434.0,
    "GW191103_012549": 1256779567.5,
    "GW191126_115259": 1258804397.6,
    "GW191204_110529": 1259492747.5,
    "GW200216_220804": 1265926102.8,
    "GW200220_124850": 1266238148.1,
    "GW230601_224134": 1369694512.1,
    "GW230605_065343": 1369983241.5,
    "GW230606_004305": 1370047403.8,
    "GW230608_205047": 1370292665.2,
    "GW230609_064958": 1370328616.3,
    "GW230624_113103": 1371641481.7,
    "GW230627_015337": 1371866035.8,
    "GW230628_231200": 1372029138.4,
    "GW230630_125806": 1372165104.9,
    "GW230630_234532": 1372203950.4,
    "GW230702_185453": 1372359311.7,
    "GW230704_021211": 1372471949.2,
    "GW230704_212616": 1372541194.7,
    "GW230706_104333": 1372675431.2,
    "GW230707_124047": 1372768865.3,
    "GW230708_053705": 1372829843.1,
    "GW230708_230935": 1372892993.5,
    "GW230709_122727": 1372940865.2,
    "GW230712_090405": 1373187863.9,
    "GW230723_101834": 1374142732.4,
    "GW230726_002940": 1374366598.1,
    "GW230729_082317": 1374654215.2,
    "GW230731_215307": 1374875605.9,
    "GW230803_033412": 1375068870.4,
    "GW230805_034249": 1375242188.0,
    "GW230806_204041": 1375389659.9,
    "GW230811_032116": 1375759294.3,
    "GW230814_061920": 1376029178.5,
    "GW230814_230901": 1376089759.8,
    "GW230819_171910": 1376500768.4,
    "GW230820_212515": 1376601934.0,
    "GW230824_033047": 1376883065.7,
    "GW230825_041334": 1376972032.5,
    "GW230831_015414": 1377482072.1,
    "GW230904_051013": 1377839431.1,
    "GW230911_195324": 1378497222.2,
    "GW230914_111401": 1378725259.7,
    "GW230919_215712": 1379195850.0,
    "GW230920_071124": 1379229102.7,
    "GW230922_020344": 1379383442.9,
    "GW230922_040658": 1379390836.1,
    "GW230924_124453": 1379594711.8,
    "GW230927_043729": 1379824667.1,
    "GW230927_153832": 1379864330.9,
    "GW230928_215827": 1379973525.1,
    "GW230930_110730": 1380107268.4,
    "GW231001_140220": 1380204158.7,
    "GW231004_232346": 1380497044.3,
    "GW231005_021030": 1380507049.0,
    "GW231005_091549": 1380532567.5,
    "GW231008_142521": 1380810339.8,
    "GW231014_040532": 1381291551.0,
    "GW231018_233037": 1381707055.0,
    "GW231020_142947": 1381847405.6,
    "GW231028_153006": 1382542224.3,
    "GW231102_071736": 1382944674.4,
    "GW231104_133418": 1383140076.9,
    "GW231108_125142": 1383483120.5,
    "GW231110_040320": 1383624218.2,
    "GW231113_122623": 1383913601.9,
    "GW231113_200417": 1383941075.9,
    "GW231114_043211": 1383971549.2,
    "GW231118_005626": 1384304204.8,
    "GW231118_071402": 1384326860.2,
    "GW231118_090602": 1384333580.0,
    "GW231119_075248": 1384415586.1,
    "GW231123_135430": 1384782888.7,
    "GW231127_165300": 1385139198.9,
    "GW231129_081745": 1385281083.6,
    "GW231206_233134": 1385940712.5,
    "GW231206_233901": 1385941159.5,
    "GW231213_111417": 1386501275.9,
    "GW231221_135041": 1387201859.3,
    "GW231223_032836": 1387337334.1,
    "GW231223_075055": 1387353073.3,
    "GW231223_202619": 1387398397.0,
    "GW231224_024321": 1387421020.0,
    "GW231226_101520": 1387620938.3,
    "GW231230_170116": 1387990895.0,
    "GW231231_154016": 1388072434.7,
    "GW240104_164932": 1388422190.6,
    "GW240107_013215": 1388626353.7,
}

#: GWOSC 4096 s, 4 kHz files per event (H1 and L1 urls are the same with H-H1 -> L-L1)
_H1_FILES = {
    "GW150914": "https://gwosc.org/archive/data/O1/1126170624/H-H1_LOSC_4_V1-1126256640-4096.hdf5",
    "GW151226": "https://gwosc.org/eventapi/json/GWTC-1-confident/GW151226/v2/H-H1_GWOSC_4KHZ_R1-1135134303-4096.hdf5",
    "GW170104": "https://gwosc.org/archive/data/O2_4KHZ_R1/1167065088/H-H1_GWOSC_O2_4KHZ_R1-1167556608-4096.hdf5",
    "GW170814": "https://gwosc.org/archive/data/O2_4KHZ_R1/1185939456/H-H1_GWOSC_O2_4KHZ_R1-1186738176-4096.hdf5",
    "GW190412": "https://gwosc.org/archive/data/O3a_4KHZ_R1/1238368256/H-H1_GWOSC_O3a_4KHZ_R1-1239080960-4096.hdf5",
    "GW190521": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190521/v4/H-H1_GWOSC_4KHZ_R1-1242440920-4096.hdf5",
    # batch 2026-12-25: the event API's 4 kHz 4096 s files
    "GW151012": "https://gwosc.org/archive/data/O1/1128267776/H-H1_LOSC_4_V1-1128677376-4096.hdf5",
    "GW170729": "https://gwosc.org/archive/data/O2_4KHZ_R1/1184890880/H-H1_GWOSC_O2_4KHZ_R1-1185386496-4096.hdf5",
    "GW170809": "https://gwosc.org/archive/data/O2_4KHZ_R1/1185939456/H-H1_GWOSC_O2_4KHZ_R1-1186299904-4096.hdf5",
    "GW170818": "https://gwosc.org/archive/data/O2_4KHZ_R1/1186988032/H-H1_GWOSC_O2_4KHZ_R1-1187057664-4096.hdf5",
    "GW170823": "https://gwosc.org/archive/data/O2_4KHZ_R1/1186988032/H-H1_GWOSC_O2_4KHZ_R1-1187528704-4096.hdf5",
    "GW190408_181802": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190408_181802/v2/H-H1_GWOSC_4KHZ_R1-1238780653-4096.hdf5",
    "GW190421_213856": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190421_213856/v2/H-H1_GWOSC_4KHZ_R1-1239915907-4096.hdf5",
    "GW190512_180714": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190512_180714/v2/H-H1_GWOSC_4KHZ_R1-1241717605-4096.hdf5",
    "GW190517_055101": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190517_055101/v2/H-H1_GWOSC_4KHZ_R1-1242105432-4096.hdf5",
    "GW190519_153544": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190519_153544/v2/H-H1_GWOSC_4KHZ_R1-1242313315-4096.hdf5",
    "GW190521_074359": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190521_074359/v2/H-H1_GWOSC_4KHZ_R1-1242457810-4096.hdf5",
    "GW190602_175927": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190602_175927/v2/H-H1_GWOSC_4KHZ_R1-1243531537-4096.hdf5",
    "GW190706_222641": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190706_222641/v2/H-H1_GWOSC_4KHZ_R1-1246485172-4096.hdf5",
    "GW190707_093326": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190707_093326/v2/H-H1_GWOSC_4KHZ_R1-1246525177-4096.hdf5",
    "GW190720_000836": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190720_000836/v2/H-H1_GWOSC_4KHZ_R1-1247614487-4096.hdf5",
    "GW190727_060333": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190727_060333/v2/H-H1_GWOSC_4KHZ_R1-1248240584-4096.hdf5",
    "GW190728_064510": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190728_064510/v2/H-H1_GWOSC_4KHZ_R1-1248329481-4096.hdf5",
    "GW190828_063405": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190828_063405/v2/H-H1_GWOSC_4KHZ_R1-1251007216-4096.hdf5",
    "GW190828_065509": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190828_065509/v2/H-H1_GWOSC_4KHZ_R1-1251008480-4096.hdf5",
    "GW190915_235702": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190915_235702/v2/H-H1_GWOSC_4KHZ_R1-1252624993-4096.hdf5",
    "GW191129_134029": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191129_134029/v1/H-H1_GWOSC_4KHZ_R1-1259068000-4096.hdf5",
    "GW191204_171526": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191204_171526/v1/H-H1_GWOSC_4KHZ_R1-1259512896-4096.hdf5",
    "GW191215_223052": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191215_223052/v1/H-H1_GWOSC_4KHZ_R1-1260482223-4096.hdf5",
    "GW191222_033537": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191222_033537/v1/H-H1_GWOSC_4KHZ_R1-1261018908-4096.hdf5",
    "GW191230_180458": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191230_180458/v1/H-H1_GWOSC_4KHZ_R1-1261762269-4096.hdf5",
    "GW200128_022011": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200128_022011/v1/H-H1_GWOSC_4KHZ_R1-1264211182-4096.hdf5",
    "GW200202_154313": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200202_154313/v1/H-H1_GWOSC_4KHZ_R1-1264691364-4096.hdf5",
    "GW200208_130117": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200208_130117/v1/H-H1_GWOSC_4KHZ_R1-1265200048-4096.hdf5",
    "GW200219_094415": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200219_094415/v1/H-H1_GWOSC_4KHZ_R1-1266138626-4096.hdf5",
    "GW200224_222234": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200224_222234/v1/H-H1_GWOSC_4KHZ_R1-1266616125-4096.hdf5",
    "GW200225_060421": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200225_060421/v1/H-H1_GWOSC_4KHZ_R1-1266643832-4096.hdf5",
    "GW200311_115853": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200311_115853/v1/H-H1_GWOSC_4KHZ_R1-1267961104-4096.hdf5",
    "GW200316_215756": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200316_215756/v1/H-H1_GWOSC_4KHZ_R1-1268429047-4096.hdf5",
    # batch2 2026-12-26 (GWTC-2.1/3 confident BBH at network SNR 8-10, GWTC-4.0 O4a BBH with an XPHM PE analysis)
    "GW190413_052954": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190413_052954/v2/H-H1_GWOSC_4KHZ_R1-1239166565-4096.hdf5",
    "GW190426_190642": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190426_190642/v1/H-H1_GWOSC_4KHZ_R1-1240338773-4096.hdf5",
    "GW190514_065416": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190514_065416/v2/H-H1_GWOSC_4KHZ_R1-1241850027-4096.hdf5",
    "GW190527_092055": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190527_092055/v2/H-H1_GWOSC_4KHZ_R1-1242982026-4096.hdf5",
    "GW190725_174728": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190725_174728/v1/H-H1_GWOSC_4KHZ_R1-1248110019-4096.hdf5",
    "GW190731_140936": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190731_140936/v2/H-H1_GWOSC_4KHZ_R1-1248615347-4096.hdf5",
    "GW190805_211137": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190805_211137/v1/H-H1_GWOSC_4KHZ_R1-1249072668-4096.hdf5",
    "GW190916_200658": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190916_200658/v1/H-H1_GWOSC_4KHZ_R1-1252697589-4096.hdf5",
    "GW190926_050336": "https://gwosc.org/eventapi/json/GWTC-2.1-confident/GW190926_050336/v1/H-H1_GWOSC_4KHZ_R1-1253507386-4096.hdf5",
    "GW191103_012549": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191103_012549/v1/H-H1_GWOSC_4KHZ_R1-1256777520-4096.hdf5",
    "GW191126_115259": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191126_115259/v1/H-H1_GWOSC_4KHZ_R1-1258802350-4096.hdf5",
    "GW191204_110529": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW191204_110529/v1/H-H1_GWOSC_4KHZ_R1-1259490700-4096.hdf5",
    "GW200216_220804": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200216_220804/v1/H-H1_GWOSC_4KHZ_R1-1265924055-4096.hdf5",
    "GW200220_124850": "https://gwosc.org/eventapi/json/GWTC-3-confident/GW200220_124850/v1/H-H1_GWOSC_4KHZ_R1-1266236101-4096.hdf5",
    "GW230601_224134": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1369440256/H-H1_GWOSC_O4a_4KHZ_R1-1369694208-4096.hdf5",
    "GW230605_065343": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1369440256/H-H1_GWOSC_O4a_4KHZ_R1-1369980928-4096.hdf5",
    "GW230606_004305": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1369440256/H-H1_GWOSC_O4a_4KHZ_R1-1370046464-4096.hdf5",
    "GW230608_205047": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1369440256/H-H1_GWOSC_O4a_4KHZ_R1-1370292224-4096.hdf5",
    "GW230609_064958": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1369440256/H-H1_GWOSC_O4a_4KHZ_R1-1370324992-4096.hdf5",
    "GW230624_113103": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1371537408/H-H1_GWOSC_O4a_4KHZ_R1-1371639808-4096.hdf5",
    "GW230627_015337": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1371537408/H-H1_GWOSC_O4a_4KHZ_R1-1371865088-4096.hdf5",
    "GW230628_231200": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1371537408/H-H1_GWOSC_O4a_4KHZ_R1-1372028928-4096.hdf5",
    "GW230630_125806": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1371537408/H-H1_GWOSC_O4a_4KHZ_R1-1372164096-4096.hdf5",
    "GW230630_234532": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1371537408/H-H1_GWOSC_O4a_4KHZ_R1-1372200960-4096.hdf5",
    "GW230702_185453": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1371537408/H-H1_GWOSC_O4a_4KHZ_R1-1372356608-4096.hdf5",
    "GW230704_021211": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1371537408/H-H1_GWOSC_O4a_4KHZ_R1-1372471296-4096.hdf5",
    "GW230704_212616": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1371537408/H-H1_GWOSC_O4a_4KHZ_R1-1372540928-4096.hdf5",
    "GW230706_104333": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1372585984/H-H1_GWOSC_O4a_4KHZ_R1-1372672000-4096.hdf5",
    "GW230707_124047": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1372585984/H-H1_GWOSC_O4a_4KHZ_R1-1372766208-4096.hdf5",
    "GW230708_053705": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1372585984/H-H1_GWOSC_O4a_4KHZ_R1-1372827648-4096.hdf5",
    "GW230708_230935": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1372585984/H-H1_GWOSC_O4a_4KHZ_R1-1372889088-4096.hdf5",
    "GW230709_122727": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1372585984/H-H1_GWOSC_O4a_4KHZ_R1-1372938240-4096.hdf5",
    "GW230712_090405": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1372585984/H-H1_GWOSC_O4a_4KHZ_R1-1373184000-4096.hdf5",
    "GW230723_101834": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1373634560/H-H1_GWOSC_O4a_4KHZ_R1-1374142464-4096.hdf5",
    "GW230726_002940": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1373634560/H-H1_GWOSC_O4a_4KHZ_R1-1374363648-4096.hdf5",
    "GW230729_082317": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1373634560/H-H1_GWOSC_O4a_4KHZ_R1-1374650368-4096.hdf5",
    "GW230731_215307": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1374683136/H-H1_GWOSC_O4a_4KHZ_R1-1374871552-4096.hdf5",
    "GW230803_033412": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1374683136/H-H1_GWOSC_O4a_4KHZ_R1-1375068160-4096.hdf5",
    "GW230805_034249": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1374683136/H-H1_GWOSC_O4a_4KHZ_R1-1375240192-4096.hdf5",
    "GW230806_204041": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1374683136/H-H1_GWOSC_O4a_4KHZ_R1-1375387648-4096.hdf5",
    "GW230811_032116": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1375731712/H-H1_GWOSC_O4a_4KHZ_R1-1375756288-4096.hdf5",
    "GW230814_061920": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1375731712/H-H1_GWOSC_O4a_4KHZ_R1-1376026624-4096.hdf5",
    "GW230814_230901": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1375731712/H-H1_GWOSC_O4a_4KHZ_R1-1376088064-4096.hdf5",
    "GW230819_171910": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1375731712/H-H1_GWOSC_O4a_4KHZ_R1-1376497664-4096.hdf5",
    "GW230820_212515": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1375731712/H-H1_GWOSC_O4a_4KHZ_R1-1376600064-4096.hdf5",
    "GW230824_033047": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1376780288/H-H1_GWOSC_O4a_4KHZ_R1-1376882688-4096.hdf5",
    "GW230825_041334": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1376780288/H-H1_GWOSC_O4a_4KHZ_R1-1376968704-4096.hdf5",
    "GW230831_015414": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1376780288/H-H1_GWOSC_O4a_4KHZ_R1-1377480704-4096.hdf5",
    "GW230904_051013": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1377828864/H-H1_GWOSC_O4a_4KHZ_R1-1377837056-4096.hdf5",
    "GW230911_195324": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1377828864/H-H1_GWOSC_O4a_4KHZ_R1-1378496512-4096.hdf5",
    "GW230914_111401": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1377828864/H-H1_GWOSC_O4a_4KHZ_R1-1378721792-4096.hdf5",
    "GW230919_215712": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1378877440/H-H1_GWOSC_O4a_4KHZ_R1-1379192832-4096.hdf5",
    "GW230920_071124": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1378877440/H-H1_GWOSC_O4a_4KHZ_R1-1379225600-4096.hdf5",
    "GW230922_020344": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1378877440/H-H1_GWOSC_O4a_4KHZ_R1-1379381248-4096.hdf5",
    "GW230922_040658": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1378877440/H-H1_GWOSC_O4a_4KHZ_R1-1379389440-4096.hdf5",
    "GW230924_124453": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1378877440/H-H1_GWOSC_O4a_4KHZ_R1-1379594240-4096.hdf5",
    "GW230927_043729": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1378877440/H-H1_GWOSC_O4a_4KHZ_R1-1379823616-4096.hdf5",
    "GW230927_153832": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1378877440/H-H1_GWOSC_O4a_4KHZ_R1-1379860480-4096.hdf5",
    "GW230928_215827": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1379926016/H-H1_GWOSC_O4a_4KHZ_R1-1379971072-4096.hdf5",
    "GW230930_110730": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1379926016/H-H1_GWOSC_O4a_4KHZ_R1-1380106240-4096.hdf5",
    "GW231001_140220": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1379926016/H-H1_GWOSC_O4a_4KHZ_R1-1380200448-4096.hdf5",
    "GW231004_232346": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1379926016/H-H1_GWOSC_O4a_4KHZ_R1-1380495360-4096.hdf5",
    "GW231005_021030": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1379926016/H-H1_GWOSC_O4a_4KHZ_R1-1380503552-4096.hdf5",
    "GW231005_091549": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1379926016/H-H1_GWOSC_O4a_4KHZ_R1-1380532224-4096.hdf5",
    "GW231008_142521": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1379926016/H-H1_GWOSC_O4a_4KHZ_R1-1380806656-4096.hdf5",
    "GW231014_040532": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1380974592/H-H1_GWOSC_O4a_4KHZ_R1-1381289984-4096.hdf5",
    "GW231018_233037": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1380974592/H-H1_GWOSC_O4a_4KHZ_R1-1381703680-4096.hdf5",
    "GW231020_142947": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1380974592/H-H1_GWOSC_O4a_4KHZ_R1-1381847040-4096.hdf5",
    "GW231028_153006": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1382023168/H-H1_GWOSC_O4a_4KHZ_R1-1382539264-4096.hdf5",
    "GW231102_071736": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1382023168/H-H1_GWOSC_O4a_4KHZ_R1-1382940672-4096.hdf5",
    "GW231104_133418": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1383071744/H-H1_GWOSC_O4a_4KHZ_R1-1383137280-4096.hdf5",
    "GW231108_125142": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1383071744/H-H1_GWOSC_O4a_4KHZ_R1-1383481344-4096.hdf5",
    "GW231110_040320": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1383071744/H-H1_GWOSC_O4a_4KHZ_R1-1383620608-4096.hdf5",
    "GW231113_122623": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1383071744/H-H1_GWOSC_O4a_4KHZ_R1-1383911424-4096.hdf5",
    "GW231113_200417": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1383071744/H-H1_GWOSC_O4a_4KHZ_R1-1383940096-4096.hdf5",
    "GW231114_043211": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1383071744/H-H1_GWOSC_O4a_4KHZ_R1-1383968768-4096.hdf5",
    "GW231118_005626": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/H-H1_GWOSC_O4a_4KHZ_R1-1384300544-4096.hdf5",
    "GW231118_071402": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/H-H1_GWOSC_O4a_4KHZ_R1-1384325120-4096.hdf5",
    "GW231118_090602": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/H-H1_GWOSC_O4a_4KHZ_R1-1384333312-4096.hdf5",
    "GW231119_075248": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/H-H1_GWOSC_O4a_4KHZ_R1-1384415232-4096.hdf5",
    "GW231123_135430": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/H-H1_GWOSC_O4a_4KHZ_R1-1384779776-4096.hdf5",
    "GW231127_165300": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1384120320/H-H1_GWOSC_O4a_4KHZ_R1-1385136128-4096.hdf5",
    "GW231129_081745": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1385168896/H-H1_GWOSC_O4a_4KHZ_R1-1385279488-4096.hdf5",
    "GW231206_233134": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1385168896/H-H1_GWOSC_O4a_4KHZ_R1-1385938944-4096.hdf5",
    "GW231206_233901": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1385168896/H-H1_GWOSC_O4a_4KHZ_R1-1385938944-4096.hdf5",
    "GW231213_111417": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1386217472/H-H1_GWOSC_O4a_4KHZ_R1-1386500096-4096.hdf5",
    "GW231221_135041": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1386217472/H-H1_GWOSC_O4a_4KHZ_R1-1387200512-4096.hdf5",
    "GW231223_032836": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1387266048/H-H1_GWOSC_O4a_4KHZ_R1-1387335680-4096.hdf5",
    "GW231223_075055": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1387266048/H-H1_GWOSC_O4a_4KHZ_R1-1387352064-4096.hdf5",
    "GW231223_202619": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1387266048/H-H1_GWOSC_O4a_4KHZ_R1-1387397120-4096.hdf5",
    "GW231224_024321": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1387266048/H-H1_GWOSC_O4a_4KHZ_R1-1387417600-4096.hdf5",
    "GW231226_101520": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1387266048/H-H1_GWOSC_O4a_4KHZ_R1-1387618304-4096.hdf5",
    "GW231230_170116": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1387266048/H-H1_GWOSC_O4a_4KHZ_R1-1387986944-4096.hdf5",
    "GW231231_154016": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1387266048/H-H1_GWOSC_O4a_4KHZ_R1-1388068864-4096.hdf5",
    "GW240104_164932": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1388314624/H-H1_GWOSC_O4a_4KHZ_R1-1388421120-4096.hdf5",
    "GW240107_013215": "https://gwosc.org/archive/data/O4a_4KHZ_R1/1388314624/H-H1_GWOSC_O4a_4KHZ_R1-1388625920-4096.hdf5",
}
FILES = {e: {"H1": u, "L1": u.replace("/H-H1_", "/L-L1_")} for e, u in _H1_FILES.items()}

#: the analysis span starts this long after the file start (GW150914: 1126256896 = file start + 256 s) and runs
#: to the end of the 4096 s file, 3840 s in all
SPAN_OFFSET = 256.0
SPAN = 3840.0
MIN_SPAN = 1024.0       # shortest clean span accepted when the file has NaN gaps
MIN_PRE = 128.0         # s kept before the merger when it sits early in its file (some O4a event files are not
                        # centred on the event): the span then starts earlier than SPAN_OFFSET


def register_event(name: str, gps: float, h1_url: str, l1_url: str | None = None) -> None:
    """Add an event at run time (one call per event; the GWOSC ``gwosc.locate.get_event_urls`` gives the urls)."""
    EVENTS[name] = float(gps)
    FILES[name] = {"H1": h1_url, "L1": l1_url or h1_url.replace("/H-H1_", "/L-L1_")}


def file_start(event: str) -> float:
    """GPS start of the event's GWOSC file (from its name: ``...-<gps>-<duration>.hdf5``)."""
    return float(FILES[event]["H1"].rsplit("-", 2)[1])


def default_t0(event: str) -> float:
    """Start of the event's default analysis span: file start + SPAN_OFFSET, or earlier (down to the file start) so
    that at least MIN_PRE s precede the merger."""
    fs = file_start(event)
    return fs + min(SPAN_OFFSET, max(0.0, EVENTS[event] - fs - MIN_PRE))


def _path(event: str, ifo: str) -> Path:
    url = FILES[event][ifo]
    path = DATA_DIR / url.rsplit("/", 1)[1]
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        print(f"downloading {path.name} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def load_strain(event: str, ifo: str, start: float, end: float) -> TimeSeries:
    """Strain for ``ifo`` between GPS ``start`` and ``end``, downloading the bulk file on first use."""
    return TimeSeries.read(_path(event, ifo), format="hdf5.gwosc").crop(start, end)


def clean_span(name: str, t0: float, duration: float, min_span: float = MIN_SPAN) -> tuple[float, float]:
    """Longest span inside ``[t0, t0 + duration]`` with no NaN in either detector that contains the merger.

    Returns ``(t0, duration)`` on whole seconds; raises ``ValueError`` if it is shorter than ``min_span``."""
    gps = EVENTS[name]
    bad = None
    for ifo in ("H1", "L1"):
        ts = load_strain(name, ifo, t0, t0 + duration)
        fs = float(ts.sample_rate.value)
        x = np.asarray(ts.value)
        n = int(len(x) // fs)
        b = np.isnan(x[:int(n * fs)]).reshape(n, -1).any(axis=1)     # per whole second
        bad = b if bad is None else bad[:n] | b[:len(bad)]
    i_m = int((gps - t0) // 1)
    if bad[i_m]:
        raise ValueError(f"{name}: NaN at the merger")
    lo = i_m
    while lo > 0 and not bad[lo - 1]:
        lo -= 1
    hi = i_m
    while hi < len(bad) - 1 and not bad[hi + 1]:
        hi += 1
    span = hi + 1 - lo
    if span < min_span:
        raise ValueError(f"{name}: longest clean span around the merger is {span} s < {min_span:g} s")
    return float(t0 + lo), float(span)


def load_event(name: str = "GW150914", t0: float | None = None, duration: float | None = None,
               protect: tuple[float, float] = (-4.0, 1.0), crop_nans: bool = False):
    """H1 and L1 :class:`~overtone.core.Event` with the merger window ``gps + protect`` marked protected.

    ``t0`` / ``duration`` default to :func:`default_t0` (the event file's start + SPAN_OFFSET unless the merger
    sits in the file's first SPAN_OFFSET + MIN_PRE s) and SPAN (GW150914: GPS 1126256896, 3840 s). Raises ``ValueError`` (naming the detector) if the strain contains NaN samples, unless
    ``crop_nans``: then the span is cropped to the longest NaN-free span containing the merger (:func:`clean_span`).
    """
    from overtone.core.segment import Event, Interval, Segment

    gps = EVENTS[name]
    if t0 is None:
        t0 = default_t0(name)
    if duration is None:
        duration = SPAN
    if crop_nans:
        t0, duration = clean_span(name, t0, duration)
    mask = Interval(gps + protect[0], gps + protect[1], "protected")
    segments = {}
    for ifo in ("H1", "L1"):
        ts = load_strain(name, ifo, t0, t0 + duration)
        data = np.asarray(ts.value, dtype=np.float64)
        k = int(np.sum(np.isnan(data)))
        if k:
            raise ValueError(f"{ifo}: {k} NaN samples in [{t0}, {t0+duration}]")
        segments[ifo] = Segment(data, float(ts.sample_rate.value), float(t0), ifo, name, (mask,))
    return Event(name, gps, segments)


# ------------------------------------------------------------------ GW170814 auxiliary-channel release
# GWOSC serves the whole release as ONE tar (~19 GB, HDF5, 64 s per file, H1 then L1, not time-ordered).
# The server supports HTTP range requests, so we index the tar by reading only its 512-byte member headers
# and then download just the members we want.
AUX_URL = "https://gwosc.org/aux/hdf/"
AUX_DIR = DATA_DIR / "aux_GW170814"
AUX_SPAN = (1186736448, 1186747264)   # GPS span of the release files (64 s before the nominal start)


def _range(url, start, length):
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        if resp.status != 206:
            raise RuntimeError(f"server ignored the range request (HTTP {resp.status})")
        return resp.read()


def aux_index(url=AUX_URL, refresh=False):
    """DataFrame of all tar members: name, ifo, gps, data offset, size. Cached as CSV in AUX_DIR."""
    import re
    import pandas as pd
    cache = AUX_DIR / "index.csv"
    if cache.exists() and not refresh:
        return pd.read_csv(cache)
    rows, pos = [], 0
    while True:
        hdr = _range(url, pos, 512)
        if hdr.strip(b"\0") == b"":            # two zero blocks mark the end of the archive
            break
        name = hdr[:100].split(b"\0", 1)[0].decode()
        size = int(hdr[124:136].split(b"\0", 1)[0].strip() or b"0", 8)
        m = re.search(r"([HL]1)_AUXR-(\d+)-(\d+)\.h5$", name)
        if m:
            rows.append({"name": name, "ifo": m[1], "gps": int(m[2]), "duration": int(m[3]),
                         "offset": pos + 512, "size": size})
        pos += 512 + (size + 511) // 512 * 512
    df = pd.DataFrame(rows).sort_values(["ifo", "gps"], ignore_index=True)
    AUX_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def fetch_aux(row, url=AUX_URL, chunk=8 << 20):
    """Download one indexed member (a row of :func:`aux_index`) into AUX_DIR; returns its path."""
    path = AUX_DIR / row["name"].rsplit("/", 1)[1]
    if path.exists() and path.stat().st_size == row["size"]:
        return path
    tmp = path.with_suffix(".part")
    with open(tmp, "wb") as fh:
        for s in range(0, int(row["size"]), chunk):
            fh.write(_range(url, int(row["offset"]) + s, min(chunk, int(row["size"]) - s)))
    tmp.rename(path)
    return path


def pick_scattered(index, ifo, n=10):
    """n members for ``ifo`` spread evenly over the release span (first and last included)."""
    import numpy as np
    sub = index[index.ifo == ifo].reset_index(drop=True)
    return sub.iloc[np.unique(np.round(np.linspace(0, len(sub) - 1, n)).astype(int))]


#: the event's file id in the LVK PE data releases (overtone.models.external_signal.pe: GWTC-2.1, Zenodo 6513631, for
#: O1-O3a; GWTC-3, Zenodo 8177023, for O3b; GWTC-4.0, Zenodo 17602505, for O4a; pe.release_for picks it from
#: the GPS time)
PE_FILES = {
    "GW150914": "GW150914_095045",
    "GW151226": "GW151226_033853",
    "GW170104": "GW170104_101158",
    "GW170814": "GW170814_103043",
    "GW190412": "GW190412_053044",
    "GW190521": "GW190521_030229",
    "GW151012": "GW151012_095443",
    "GW170729": "GW170729_185629",
    "GW170809": "GW170809_082821",
    "GW170818": "GW170818_022509",
    "GW170823": "GW170823_131358",
    "GW190408_181802": "GW190408_181802",
    "GW190421_213856": "GW190421_213856",
    "GW190512_180714": "GW190512_180714",
    "GW190517_055101": "GW190517_055101",
    "GW190519_153544": "GW190519_153544",
    "GW190521_074359": "GW190521_074359",
    "GW190602_175927": "GW190602_175927",
    "GW190706_222641": "GW190706_222641",
    "GW190707_093326": "GW190707_093326",
    "GW190720_000836": "GW190720_000836",
    "GW190727_060333": "GW190727_060333",
    "GW190728_064510": "GW190728_064510",
    "GW190828_063405": "GW190828_063405",
    "GW190828_065509": "GW190828_065509",
    "GW190915_235702": "GW190915_235702",
    "GW191129_134029": "GW191129_134029",
    "GW191204_171526": "GW191204_171526",
    "GW191215_223052": "GW191215_223052",
    "GW191222_033537": "GW191222_033537",
    "GW191230_180458": "GW191230_180458",
    "GW200128_022011": "GW200128_022011",
    "GW200202_154313": "GW200202_154313",
    "GW200208_130117": "GW200208_130117",
    "GW200219_094415": "GW200219_094415",
    "GW200224_222234": "GW200224_222234",
    "GW200225_060421": "GW200225_060421",
    "GW200311_115853": "GW200311_115853",
    "GW200316_215756": "GW200316_215756",
    # batch2 2026-12-26 (GWTC-2.1/3 confident BBH at network SNR 8-10, GWTC-4.0 O4a BBH with an XPHM PE analysis)
    "GW190413_052954": "GW190413_052954",
    "GW190426_190642": "GW190426_190642",
    "GW190514_065416": "GW190514_065416",
    "GW190527_092055": "GW190527_092055",
    "GW190725_174728": "GW190725_174728",
    "GW190731_140936": "GW190731_140936",
    "GW190805_211137": "GW190805_211137",
    "GW190916_200658": "GW190916_200658",
    "GW190926_050336": "GW190926_050336",
    "GW191103_012549": "GW191103_012549",
    "GW191126_115259": "GW191126_115259",
    "GW191204_110529": "GW191204_110529",
    "GW200216_220804": "GW200216_220804",
    "GW200220_124850": "GW200220_124850",
    "GW230601_224134": "GW230601_224134",
    "GW230605_065343": "GW230605_065343",
    "GW230606_004305": "GW230606_004305",
    "GW230608_205047": "GW230608_205047",
    "GW230609_064958": "GW230609_064958",
    "GW230624_113103": "GW230624_113103",
    "GW230627_015337": "GW230627_015337",
    "GW230628_231200": "GW230628_231200",
    "GW230630_125806": "GW230630_125806",
    "GW230630_234532": "GW230630_234532",
    "GW230702_185453": "GW230702_185453",
    "GW230704_021211": "GW230704_021211",
    "GW230704_212616": "GW230704_212616",
    "GW230706_104333": "GW230706_104333",
    "GW230707_124047": "GW230707_124047",
    "GW230708_053705": "GW230708_053705",
    "GW230708_230935": "GW230708_230935",
    "GW230709_122727": "GW230709_122727",
    "GW230712_090405": "GW230712_090405",
    "GW230723_101834": "GW230723_101834",
    "GW230726_002940": "GW230726_002940",
    "GW230729_082317": "GW230729_082317",
    "GW230731_215307": "GW230731_215307",
    "GW230803_033412": "GW230803_033412",
    "GW230805_034249": "GW230805_034249",
    "GW230806_204041": "GW230806_204041",
    "GW230811_032116": "GW230811_032116",
    "GW230814_061920": "GW230814_061920",
    "GW230814_230901": "GW230814_230901",
    "GW230819_171910": "GW230819_171910",
    "GW230820_212515": "GW230820_212515",
    "GW230824_033047": "GW230824_033047",
    "GW230825_041334": "GW230825_041334",
    "GW230831_015414": "GW230831_015414",
    "GW230904_051013": "GW230904_051013",
    "GW230911_195324": "GW230911_195324",
    "GW230914_111401": "GW230914_111401",
    "GW230919_215712": "GW230919_215712",
    "GW230920_071124": "GW230920_071124",
    "GW230922_020344": "GW230922_020344",
    "GW230922_040658": "GW230922_040658",
    "GW230924_124453": "GW230924_124453",
    "GW230927_043729": "GW230927_043729",
    "GW230927_153832": "GW230927_153832",
    "GW230928_215827": "GW230928_215827",
    "GW230930_110730": "GW230930_110730",
    "GW231001_140220": "GW231001_140220",
    "GW231004_232346": "GW231004_232346",
    "GW231005_021030": "GW231005_021030",
    "GW231005_091549": "GW231005_091549",
    "GW231008_142521": "GW231008_142521",
    "GW231014_040532": "GW231014_040532",
    "GW231018_233037": "GW231018_233037",
    "GW231020_142947": "GW231020_142947",
    "GW231028_153006": "GW231028_153006",
    "GW231102_071736": "GW231102_071736",
    "GW231104_133418": "GW231104_133418",
    "GW231108_125142": "GW231108_125142",
    "GW231110_040320": "GW231110_040320",
    "GW231113_122623": "GW231113_122623",
    "GW231113_200417": "GW231113_200417",
    "GW231114_043211": "GW231114_043211",
    "GW231118_005626": "GW231118_005626",
    "GW231118_071402": "GW231118_071402",
    "GW231118_090602": "GW231118_090602",
    "GW231119_075248": "GW231119_075248",
    "GW231123_135430": "GW231123_135430",
    "GW231127_165300": "GW231127_165300",
    "GW231129_081745": "GW231129_081745",
    "GW231206_233134": "GW231206_233134",
    "GW231206_233901": "GW231206_233901",
    "GW231213_111417": "GW231213_111417",
    "GW231221_135041": "GW231221_135041",
    "GW231223_032836": "GW231223_032836",
    "GW231223_075055": "GW231223_075055",
    "GW231223_202619": "GW231223_202619",
    "GW231224_024321": "GW231224_024321",
    "GW231226_101520": "GW231226_101520",
    "GW231230_170116": "GW231230_170116",
    "GW231231_154016": "GW231231_154016",
    "GW240104_164932": "GW240104_164932",
    "GW240107_013215": "GW240107_013215",
}
