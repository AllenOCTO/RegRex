import numpy as np
import tensorflow as tf
import torch
from crested.tl.losses._cosinemse_log import CosineMSELogLoss

from enhancerdesigner.models.dilated_cnn import DilatedCNN
from enhancerdesigner.utils.logger import setup_logger

logger = setup_logger("model_porting_crested_keras_to_ed_pytorch")

MODEL_PATH = "/data/nelson/models/WB/WMB_subclass_AIT21_model_07_26_2025_90.keras"

# Target names for the brain cell types — must stay in sync with the
# AnnData obs_names used during training.
TARGET_NAMES = [
    "001_CLA_EPd_CTX_Car3_Glut",
    "002_IT_EP_CLA_Glut",
    "003_L5_6_IT_TPE_ENT_Glut",
    "004_L6_IT_CTX_Glut",
    "005_L5_IT_CTX_Glut",
    "006_L4_5_IT_CTX_Glut",
    "007_L2_3_IT_CTX_Glut",
    "008_L2_3_IT_ENT_Glut",
    "009_L2_3_IT_PIR_ENTl_Glut",
    "010_IT_AON_TT_DP_Glut",
    "011_L2_IT_ENT_po_Glut",
    "012_MEA_Slc17a7_Glut",
    "013_COAp_Grxcr2_Glut",
    "014_LA_BLA_BMA_PA_Glut",
    "015_ENTmv_PA_COAp_Glut",
    "016_CA1_ProS_Glut",
    "017_CA3_Glut",
    "018_L2_IT_PPP_APr_Glut",
    "019_L2_3_IT_PPP_Glut",
    "020_L2_3_IT_RSP_Glut",
    "021_L4_RSP_ACA_Glut",
    "022_L5_ET_CTX_Glut",
    "023_SUB_ProS_Glut",
    "024_L5_PPP_Glut",
    "025_CA2_FC_IG_Glut",
    "026_NLOT_Rho_Glut",
    "027_L6b_EPd_Glut",
    "028_L6b_CT_ENT_Glut",
    "029_L6b_CTX_Glut",
    "030_L6_CT_CTX_Glut",
    "031_CT_SUB_Glut",
    "032_L5_NP_CTX_Glut",
    "033_NP_SUB_Glut",
    "034_NP_PPP_Glut",
    "035_OB_Eomes_Ms4a15_Glut",
    "036_HPF_CR_Glut",
    "037_DG_Glut",
    "038_DG_PIR_Ex_IMN",
    "039_OB_Meis2_Thsd7b_Gaba",
    "040_OB_Trdn_Gaba",
    "041_OB_in_Frmd7_Gaba",
    "042_OB_out_Frmd7_Gaba",
    "043_OB_mi_Frmd7_Gaba",
    "044_OB_Dopa_Gaba",
    "045_OB_STR_CTX_Inh_IMN",
    "046_Vip_Gaba",
    "047_Sncg_Gaba",
    "048_RHP_COA_Ndnf_Gaba",
    "049_Lamp5_Gaba",
    "050_Lamp5_Lhx6_Gaba",
    "051_Pvalb_chandelier_Gaba",
    "052_Pvalb_Gaba",
    "053_Sst_Gaba",
    "054_STR_Prox1_Lhx6_Gaba",
    "055_STR_Lhx8_Gaba",
    "056_Sst_Chodl_Gaba",
    "057_NDB_SI_MA_STRv_Lhx8_Gaba",
    "058_PAL_STR_Gaba_Chol",
    "059_GPe_SI_Sox6_Cyp26b1_Gaba",
    "060_OT_D3_Folh1_Gaba",
    "061_STR_D1_Gaba",
    "062_STR_D2_Gaba",
    "063_STR_D1_Sema5a_Gaba",
    "064_STR_PAL_Chst9_Gaba",
    "065_IA_Mgp_Gaba",
    "066_NDB_SI_ant_Prdm12_Gaba",
    "067_LSX_Sall3_Pax6_Gaba",
    "068_LSX_Otx2_Gaba",
    "069_LSX_Nkx2_1_Gaba",
    "070_LSX_Prdm12_Slit2_Gaba",
    "071_LSX_Prdm12_Zeb2_Gaba",
    "072_LSX_Sall3_Lmo1_Gaba",
    "073_MEA_BST_Sox6_Gaba",
    "074_MEA_BST_Lhx6_Sp9_Gaba",
    "075_MEA_BST_Lhx6_Nr2e1_Gaba",
    "076_MEA_BST_Lhx6_Nfib_Gaba",
    "077_CEA_BST_Gal_Avp_Gaba",
    "078_SI_MA_ACB_Ebf1_Bnc2_Gaba",
    "079_CEA_BST_Six3_Cyp26b1_Gaba",
    "080_CEA_AAA_BST_Six3_Sp9_Gaba",
    "081_ACB_BST_FS_D1_Gaba",
    "082_CEA_BST_Ebf1_Pdyn_Gaba",
    "083_CEA_BST_Rai14_Pdyn_Crh_Gaba",
    "084_BST_SI_AAA_Six3_Slc22a3_Gaba",
    "085_SI_MPO_LPO_Lhx8_Gaba",
    "086_MPO_ADP_Lhx8_Gaba",
    "087_MPN_MPO_LPO_Lhx6_Zfhx3_Gaba",
    "088_BST_Tac2_Gaba",
    "089_PVR_Six3_Sox3_Gaba",
    "090_BST_MPN_Six3_Nrgn_Gaba",
    "091_ARH_PVi_Six6_Dopa_Gaba",
    "092_TMv_PMv_Tbx3_Hist_Gaba",
    "093_RT_ZI_Gnb3_Gaba",
    "094_SCH_Six6_Cdc14a_Gaba",
    "095_DMH_Prdm13_Gaba",
    "096_PVHd_Gsc_Gaba",
    "097_PVHd_SBPV_Six3_Prox1_Gaba",
    "098_AHN_SBPV_PVHd_Pdrm12_Gaba",
    "099_SBPV_PVa_Six6_Satb2_Gaba",
    "100_AHN_Onecut3_Gaba",
    "101_ZI_Pax6_Gaba",
    "102_DMH_LHA_Gsx1_Gaba",
    "103_PVHd_DMH_Lhx6_Gaba",
    "104_TU_ARH_Otp_Six6_Gaba",
    "105_TMd_DMH_Foxd2_Gaba",
    "106_PVpo_VMPO_MPN_Hmx2_Gaba",
    "107_DMH_Hmx2_Gaba",
    "108_ARH_PVp_Tbx3_Gaba",
    "109_LGv_ZI_Otx2_Gaba",
    "110_BST_po_Iigp1_Glut",
    "111_TRS_BAC_Sln_Glut",
    "112_GPi_Tbr1_Cngb3_Gaba_Glut",
    "113_MEA_COA_BMA_Ccdc42_Glut",
    "114_COAa_PAA_MEA_Barhl2_Glut",
    "115_MS_SF_Bsx_Glut",
    "116_AVPV_MEPO_SFO_Tbr1_Glut",
    "117_LHA_Barhl2_Glut",
    "118_ADP_MPO_Trp73_Glut",
    "119_SI_MA_LPO_LHA_Skor1_Glut",
    "120_MEA_Otp_Foxp2_Glut",
    "121_MEA_BST_Otp_Zic2_Glut",
    "122_LHA_MEA_Otp_Glut",
    "123_DMH_Nkx2_4_Glut",
    "124_MPN_MPO_PVpo_Hmx2_Glut",
    "125_DMH_Hmx2_Glut",
    "126_ARH_PVp_Tbx3_Glut",
    "127_DMH_LHA_Vgll2_Glut",
    "128_VMH_Fezf1_Glut",
    "129_VMH_Nr5a1_Glut",
    "130_LHA_Pmch_Glut",
    "131_LHA_AHN_PVH_Otp_Trh_Glut",
    "132_AHN_RCH_LHA_Otp_Fezf1_Glut",
    "133_PVH_SO_PVa_Otp_Glut",
    "134_PH_ant_LHA_Otp_Bsx_Glut",
    "135_STN_PSTN_Pitx2_Glut",
    "136_PMv_TMv_Pitx2_Glut",
    "137_PH_an_Pitx2_Glut",
    "138_PH_Pitx2_Glut",
    "139_PH_LHA_Foxb1_Glut",
    "140_PMd_LHA_Foxb1_Glut",
    "141_PH_SUM_Foxa1_Glut",
    "142_HY_Gnrh1_Glut",
    "143_MM_ant_Foxb1_Glut",
    "144_MM_Foxb1_Glut",
    "145_MH_Tac2_Glut",
    "146_LH_Pou4f1_Sox1_Glut",
    "147_AD_Serpinb7_Glut",
    "148_AV_Col27a1_Glut",
    "149_PVT_PT_Ntrk1_Glut",
    "150_CM_IAD_CL_PCN_Sema5b_Glut",
    "151_TH_Prkcd_Grin2c_Glut",
    "152_RE_Xi_Nox4_Glut",
    "153_MG_POL_SGN_Nts_Glut",
    "154_PF_Fzd5_Glut",
    "155_PRC_PAG_Pax6_Glut",
    "156_MB_ant_ve_Dmrta2_Glut",
    "157_RN_Spp1_Glut",
    "158_MRN_PAG_Nkx6_1_Glut",
    "159_IF_RL_CLI_PAG_Foxa1_Glut",
    "160_PAG_SC_Neurod2_Meis2_Glut",
    "161_PAG_Pou4f3_Glut",
    "162_CUN_Evx2_Lhx2_Glut",
    "163_APN_C1ql2_Glut",
    "164_APN_C1ql4_Glut",
    "165_PAG_MRN_Pou3f1_Glut",
    "166_MRN_Pou3f1_C1ql4_Glut",
    "167_PRC_PAG_Tcf7l2_Irx2_Glut",
    "168_SPA_SPFm_SPFp_POL_PIL_PoT_Sp9_Glut",
    "169_PAG_SC_Pou4f1_Zic1_Glut",
    "170_PAG_MRN_Tfap2b_Glut",
    "171_PAG_Pou4f1_Bnc2_Glut",
    "172_PAG_Pou4f1_Ebf2_Glut",
    "173_PAG_Pou4f2_Glut",
    "174_PAG_Pou4f2_Mesi2_Glut",
    "175_SC_Bnc2_Glut",
    "176_SCig_Foxb1_Glut",
    "177_SCig_an_PPT_Foxb1_Glut",
    "178_SCig_Foxb1_Otx2_Glut",
    "179_SCdg_PAG_Tfap2b_Glut",
    "180_SCiw_Pitx2_Glut",
    "181_IC_Tfap2d_Maf_Glut",
    "182_CUN_PPN_Evx2_Meis2_Glut",
    "183_PBG_Mtnr1a_Glut_Chol",
    "184_PAG_Tcf24_Glut",
    "185_SCig_Tfap2b_Chrnb3_Glut",
    "186_SCop_Pou4f2_Neurod2_Glut",
    "187_SCsg_Pde5a_Glut",
    "188_SCop_Sln_Glut",
    "189_PAG_Ucn_Glut",
    "190_ND_INC_Foxd2_Glut",
    "191_PAG_MRN_Rln3_Gaba",
    "192_PPN_CUN_PCG_Otp_En1_Gaba",
    "193_MRN_PPN_CUN_Pax8_Gaba",
    "194_MRN_VTN_PPN_Pax5_Cdh23_Gaba",
    "195_SNr_VTA_Pax5_Npas1_Gaba",
    "196_PAG_PPN_Pax5_Sox21_Gaba",
    "197_SNr_Six3_Gaba",
    "198_IC_Six3_En2_Gaba",
    "199_PAG_MRN_RN_Foxa2_Gaba",
    "200_PAG_ND_PCG_Onecut1_Gaba",
    "201_PAG_RN_Nkx2_2_Otx1_Gaba",
    "202_PRT_Tcf7l2_Gaba",
    "203_LGv_SPFp_SPFm_Nkx2_2_Tcf7l2_Gaba",
    "204_SC_Otx2_Gcnt4_Gaba",
    "205_SC_PAG_Lef1_Emx2_Gaba",
    "206_SCm_PAG_Cdh23_Gaba",
    "207_SCs_Dmbx1_Gaba",
    "208_SC_Lef1_Otx2_Gaba",
    "209_SCs_Pax7_Nfia_Gaba",
    "210_PRT_Mecom_Gaba",
    "211_SC_Tnnt1_Gli3_Gaba",
    "212_SCs_Lef1_Gli3_Gaba",
    "213_SCsg_Gabrr2_Gaba",
    "214_IPN_Otp_Crisp1_Gaba",
    "215_SNc_VTA_RAmb_Foxa1_Dopa",
    "216_MB_MY_Tph2_Glut_Sero",
    "217_PB_Lmx1a_Glut",
    "218_PSV_Lmx1a_Trpv6_Glut",
    "219_PB_SUT_Tlx3_Lhx2_Glut",
    "220_PB_Pax5_Glut",
    "221_LDT_PCG_Vsx2_Lhx4_Glut",
    "222_PB_Evx2_Glut",
    "223_B_PB_Nr4a2_Glut",
    "224_PCG_PRNr_Vsx2_Nkx6_1_Glut",
    "225_PRNc_NI_SG_RPO_Vsx2_Nr4a2_Glut",
    "226_PRNc_PARN_Tlx1_Glut",
    "227_PB_PSV_Phox2b_Glut",
    "228_PSV_Pvalb_Lhx2_Glut",
    "229_PB_NTS_Phox2b_Ebf3_Lmx1b_Glut",
    "230_PRNr_Otp_Nfib_Glut",
    "231_IPN_LDT_Vsx2_Nkx6_1_Glut",
    "232_LDT_Vsx2_Nkx6_1_Nfib_Glut",
    "233_NLL_SOC_Spp1_Glut",
    "234_MEV_Ppp1r1c_Glut",
    "235_PG_TRN_LRN_Fat2_Glut",
    "236_IRN_Vip_Glut",
    "237_PRP_NI_PRNc_GRN_Otp_Glut",
    "238_NTS_Phox2b_Glut",
    "239_MARN_GRN_Pyy_Glut",
    "240_MDRNv_Lhx4_Qrfprl_Glut",
    "241_NTS_Mbnl3_Glut",
    "242_PGRNd_Dmbx1_Glut",
    "243_PGRN_PARN_MDRN_Hoxb5_Glut",
    "244_MV_SPIV_Slc6a2_Glut",
    "245_SPVI_SPVC_Tlx3_Ebf3_Glut",
    "246_CU_ECU_SPVI_Foxb1_Glut",
    "247_MV_SPIV_Phox2b_Ebf3_Lbx1_Glut",
    "248_MV_SPIV_Zic4_Neurod2_Glut",
    "249_NTS_Aldh1a2_Glut",
    "250_CBN_Neurod2_Pvalb_Glut",
    "251_NTS_Dbh_Glut",
    "252_DMX_VII_Tbx20_Chol",
    "253_IO_Fgl2_Glut",
    "254_VCO_Mafa_Meis2_Glut",
    "255_SPVO_Mafa_Meis2_Glut",
    "256_SPVC_Mafa_Glut",
    "257_SPVC_Ccdc172_Glut",
    "258_SPVC_Nmu_Glut",
    "259_MDRNd_Bves_Glut",
    "260_MDRNv_Crp_Glut",
    "261_HB_Calcb_Chol",
    "262_Pineal_Crx_Glut",
    "263_CS_RPO_Meis2_Gaba",
    "264_PRNc_Otp_Gly_Gaba",
    "265_PB_Sst_Gly_Gaba",
    "266_PRNc_Prox1_Brs3_Gly_Gaba",
    "267_CS_PRNr_PCG_Tmem163_Otp_Gaba",
    "268_CS_PRNr_DR_En1_Sox2_Gaba",
    "269_LDT_Fgf7_Gaba",
    "270_LDT_DTN_Gata3_Nfix_Gaba",
    "271_NI_RPO_Gata3_Nr4a2_Gaba",
    "272_LDT_PCG_CS_Gata3_Lhx1_Gaba",
    "273_PDTg_PCG_Pax6_Gaba",
    "274_PDTg_Otp_Shroom3_Gaba",
    "275_PDTg_Otp_Olig3_Gaba",
    "276_LDT_PCG_St18_Gaba",
    "277_DTN_LDT_IPN_Otp_Pax3_Gaba",
    "278_NLL_Gata3_Gly_Gaba",
    "279_PSV_Pax2_Gly_Gaba",
    "280_NLL_po_Pax7_Gaba",
    "281_POR_Gata3_Gly_Gaba",
    "282_POR_Spp1_Gly_Gaba",
    "283_PRP_Otp_Gly_Gaba",
    "284_GRN_IRN_MDRNd_Ikzf1_Gly_Gaba",
    "285_MY_Lhx1_Gly_Gaba",
    "286_PPY_PGRNl_Vip_Glyc_Gaba",
    "287_MV_SPIV_PRP_Dmbx1_Gly_Gaba",
    "288_MDRN_Hoxb5_Ebf2_Gly_Gaba",
    "289_MDRNd_Prox1_Pax6_Gly_Gaba",
    "290_MY_Prox1_Lmo7_Gly_Gaba",
    "291_NTS_MDRNd_Prox1_Zic1_Gly_Gaba",
    "292_MV_Nkx6_1_Gly_Gaba",
    "293_PAS_MV_Ebf2_Gly_Gaba",
    "294_MV_Pax6_Gly_Gaba",
    "295_CBN_Dmbx1_Gaba",
    "296_RPA_Pax6_Hoxb5_Gly_Gaba",
    "297_CU_ECU_Pax2_Gly_Gaba",
    "298_PRP_Gata3_Slc6a5_Gly_Gaba",
    "299_MARN_PPY_Ngfr_Gly_Gaba",
    "300_PARN_MDRNd_NTS_Gbx2_Gly_Gaba",
    "301_MV_Nr4a2_Gly_Gaba",
    "302_MV_Xdh_Gly_Gaba",
    "303_IRN_Dmbx1_Pax2_Gly_Gaba",
    "304_NTS_PARN_Neurod2_Gly_Gaba",
    "305_SPVI_SPVC_Sall3_Nfib_Gly_Gaba",
    "306_SPVI_SPVC_Sall3_Lhx1_Gly_Gaba",
    "307_RO_RPA_Pkd2l1_Gaba",
    "308_DCO_Il22_Gly_Gaba",
    "309_CB_PLI_Gly_Gaba",
    "310_CBX_Golgi_Gly_Gaba",
    "311_CBX_MLI_Megf11_Gaba",
    "312_CBX_MLI_Cdh22_Gaba",
    "313_CBX_Purkinje_Gaba",
    "314_CB_Granule_Glut",
    "315_DCO_UBC_Glut",
    "316_Bergmann_NN",
    "317_Astro_CB_NN",
    "318_Astro_NT_NN",
    "319_Astro_TE_NN",
    "320_Astro_OLF_NN",
    "321_Astroependymal_NN",
    "322_Tanycyte_NN",
    "323_Ependymal_NN",
    "324_Hypendymal_NN",
    "325_CHOR_NN",
    "326_OPC_NN",
    "327_Oligo_NN",
    "328_OEC_NN",
    "329_ABC_NN",
    "330_VLMC_NN",
    "331_Peri_NN",
    "332_SMC_NN",
    "333_Endo_NN",
    "334_Microglia_NN",
    "335_BAM_NN",
    "336_Monocytes_NN",
    "337_DC_NN",
    "338_Lymphoid_NN",
]

# Model config dict — matches conf/model/crested_dilated_cnn.yaml exactly.
# This is the single source of truth for the architecture.
MODEL_CONFIG = {
    "_target_": "enhancerdesigner.models.dilated_cnn.create_dilated_cnn",
    "seq_len": 1500,
    "output_length": 1,
    "first_conv_filters": 512,
    "first_conv_filter_size": 5,
    "first_conv_activation": {"_target_": "torch.nn.GELU"},
    "first_conv_normalization": {"_target_": "torch.nn.BatchNorm1d", "momentum": 0.1, "eps": 0.001},
    "first_conv_pool": None,
    "first_conv_dropout": {"_target_": "torch.nn.Dropout", "p": 0.1},
    "n_dil_layers": 8,
    "num_filters": 512,
    "filter_size": 3,
    "activation": {"_target_": "torch.nn.ReLU"},
    "normalization": {"_target_": "torch.nn.BatchNorm1d", "momentum": 0.1, "eps": 0.001},
    "dropout": {"_target_": "torch.nn.Dropout", "p": 0.1},
    "output_activation": {"_target_": "torch.nn.Softplus"},
    "dense_bias": True,
}


def load_keras_model(path: str) -> tf.keras.Model:
    return tf.keras.models.load_model(path, custom_objects={"CosineMSELogLoss": CosineMSELogLoss}, compile=False)


def build_pytorch_model(num_classes: int) -> DilatedCNN:
    return DilatedCNN(
        seq_len=MODEL_CONFIG["seq_len"],
        num_classes=num_classes,
        target_names=TARGET_NAMES,
        output_length=MODEL_CONFIG["output_length"],
        first_conv_filters=MODEL_CONFIG["first_conv_filters"],
        first_conv_filter_size=MODEL_CONFIG["first_conv_filter_size"],
        first_conv_activation=MODEL_CONFIG["first_conv_activation"],
        first_conv_normalization=MODEL_CONFIG["first_conv_normalization"],
        first_conv_pool=MODEL_CONFIG["first_conv_pool"],
        first_conv_dropout=MODEL_CONFIG["first_conv_dropout"],
        n_dil_layers=MODEL_CONFIG["n_dil_layers"],
        num_filters=MODEL_CONFIG["num_filters"],
        filter_size=MODEL_CONFIG["filter_size"],
        activation=MODEL_CONFIG["activation"],
        normalization=MODEL_CONFIG["normalization"],
        dropout=MODEL_CONFIG["dropout"],
        output_activation=MODEL_CONFIG["output_activation"],
        dense_bias=MODEL_CONFIG["dense_bias"],
    )


def transfer_weights(keras_model: tf.keras.Model, pytorch_model: DilatedCNN) -> None:
    def conv_w(k):
        # Keras: [W, in, out] -> PyTorch: [out, in, W]
        return torch.tensor(k).permute(2, 1, 0)

    def load_bn(pt_bn, k_weights):
        gamma, beta, mean, var = k_weights
        pt_bn.weight.data = torch.tensor(gamma)
        pt_bn.bias.data = torch.tensor(beta)
        pt_bn.running_mean.data = torch.tensor(mean)
        pt_bn.running_var.data = torch.tensor(var)

    layers = {layer.name: layer for layer in keras_model.layers}
    # First conv block
    pytorch_model.first_conv.weight.data = conv_w(layers["conv1d"].get_weights()[0])
    load_bn(pytorch_model.first_bn, layers["batch_normalization"].get_weights())
    # Dilated residual blocks
    for i, pt_block in enumerate(pytorch_model.dil_layers, start=1):
        pt_block["conv"].weight.data = conv_w(layers[f"bpnet_{i}conv"].get_weights()[0])
        load_bn(pt_block["bn"], layers[f"bpnet_{i}bn"].get_weights())
    # Output head: Keras Dense kernel [512, 59] -> PyTorch Linear weight [59, 512]
    k_dense = layers["dense_out"].get_weights()
    pytorch_model.output_linear.weight.data = torch.tensor(k_dense[0]).T
    pytorch_model.output_linear.bias.data = torch.tensor(k_dense[1])


def verify_transfer(keras_model: tf.keras.Model, pytorch_model: DilatedCNN) -> None:
    """Spot-check that weights were copied correctly (should all be ~0)."""
    layers = {layer.name: layer for layer in keras_model.layers}
    k_w = layers["conv1d"].get_weights()[0]
    pt_w = pytorch_model.first_conv.weight.data.permute(2, 1, 0).numpy()
    logger.info(f"First conv weight max diff:     {np.max(np.abs(k_w - pt_w)):.2e}")
    k_bn = layers["batch_normalization"].get_weights()
    logger.info(
        f"First BN gamma max diff:        {np.max(np.abs(k_bn[0] - pytorch_model.first_bn.weight.data.numpy())):.2e}"
    )
    logger.info(
        f"First BN running_mean max diff: {np.max(np.abs(k_bn[2] - pytorch_model.first_bn.running_mean.data.numpy())):.2e}"
    )
    k_dense = layers["dense_out"].get_weights()
    pt_w = pytorch_model.output_linear.weight.data.numpy()
    logger.info(f"Dense weight max diff:          {np.max(np.abs(k_dense[0].T - pt_w)):.2e}")


def validate(keras_model: tf.keras.Model, pytorch_model: DilatedCNN) -> None:
    """Compare outputs on identical input. Uses proper one-hot DNA sequences."""
    # Use valid one-hot DNA (not random floats) to avoid argmax ambiguity
    x_np = np.eye(4)[np.random.randint(0, 4, size=(2, 1500))].astype(np.float32)  # [2, 1500, 4]
    # Keras: one-hot float input, softplus inside Dense
    keras_model.trainable = False
    keras_out = keras_model.predict(x_np, verbose=0)  # [2, num_classes]
    print(keras_out)
    # PyTorch: integer-encoded input, softplus applied by output_activation
    pytorch_model.eval()
    x_pt = torch.tensor(x_np).argmax(dim=-1)  # [2, 1500] LongTensor
    with torch.no_grad():
        pt_out = pytorch_model(x_pt).squeeze(1).numpy()  # [2, num_classes]
    print(pt_out)
    max_abs = float(np.max(np.abs(keras_out - pt_out)))
    max_rel = float(np.max(np.abs(keras_out - pt_out) / (np.abs(keras_out) + 1e-8)))
    logger.info(f"Output range (Keras):   [{keras_out.min():.3f}, {keras_out.max():.3f}]")
    logger.info(f"Output range (PyTorch): [{pt_out.min():.3f}, {pt_out.max():.3f}]")
    logger.info(f"Max absolute diff:      {max_abs:.2e}")
    logger.info(f"Max relative diff:      {max_rel:.2e}")
    if max_rel > 1e-2:
        logger.error("Validation failed: relative diff too large")
        raise ValueError("Validation failed")
    logger.info("Validation passed.")


keras_model = load_keras_model(MODEL_PATH)
num_classes = keras_model.output_shape[-1]
logger.info(f"Loaded Keras model with {num_classes} output classes")

pytorch_model = build_pytorch_model(num_classes)
transfer_weights(keras_model, pytorch_model)
verify_transfer(keras_model, pytorch_model)
validate(keras_model, pytorch_model)

# Save as a Lightning-compatible checkpoint so
# load_dilated_cnn_from_lightning_checkpoint() can load it directly.
# BaseLightningModule requires these hyper_parameters; optimizer/scheduler/loss
# configs use no-op defaults since this checkpoint is inference-only.
hyper_parameters = {
    "mode": "single-species",
    "species": "human",
    "target_names": TARGET_NAMES,
    "model_config": MODEL_CONFIG,
    "optimizer_config": {"_target_": "torch.optim.Adam", "lr": 1e-4},
    "scheduler_config": {"_target_": "torch.optim.lr_scheduler.ConstantLR", "factor": 1.0},
    "loss_fn_config": {"_target_": "torch.nn.MSELoss"},
    "learning_rate": 1e-4,
}

# Lightning stores model weights under the "model." prefix
state_dict = {f"model.{k}": v for k, v in pytorch_model.state_dict().items()}

lightning_checkpoint = {
    "hyper_parameters": hyper_parameters,
    "state_dict": state_dict,
}

out_path = MODEL_PATH.replace(".keras", "_pytorch.ckpt")
torch.save(lightning_checkpoint, out_path)
logger.info(f"Saved Lightning checkpoint to {out_path}")
