"""Resolve pre-split CANVAS imports and serialized calculator names lazily."""

import sys
from hashlib import sha256
from importlib import import_module
from importlib.util import spec_from_loader


_FAMILIES = {
    "empirical": (
        "_lj_kernel", "eam", "eam_reader", "eam_spline", "lennard_jones",
        "manybody", "meam", "meam_tables", "sw", "tersoff", "zbl",
    ),
    "dft": ("gpw", "vasp", "vasp_static"),
    "mlip": (
        "graph", "hyff", "mace", "mace_core", "mace_field", "mace_loader", "ml",
        "native_ml", "nep", "networks",
    ),
}
_MOVED = {name: family for family, names in _FAMILIES.items() for name in names}
_PREFIX = __package__ + "."


class _LegacyImport:
    """Alias old modules, including nested pickle paths, without loading Torch."""

    @classmethod
    def find_spec(cls, fullname, path=None, target=None):
        if not fullname.startswith(_PREFIX):
            return None
        name = fullname[len(_PREFIX):]
        family = _MOVED.get(name.partition(".")[0])
        if family is None:
            return None
        return spec_from_loader(fullname, cls(_PREFIX + family + "." + name))

    def __init__(self, canonical):
        self.canonical = canonical

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # Replace the temporary module, preserving the real module's spec.
        sys.modules[module.__name__] = import_module(self.canonical)


# Run before PathFinder. An aliased package shares its canonical __path__,
# so a normal filesystem lookup would execute its child modules twice.
sys.meta_path.insert(0, _LegacyImport)


def checkpoint_class(cls):
    """Keep the original identifier for built-in potential implementations."""
    module = cls.__module__
    if module.startswith(_PREFIX):
        family, _, name = module[len(_PREFIX):].partition(".")
        if _MOVED.get(name.partition(".")[0]) == family:
            module = _PREFIX + name
    return module + "." + cls.__qualname__


# GSFE stores the complete calculator class source in its identity.
# Normalize only the specific relocated classes, never third-party code.
_RELOCATED_CLASSES = {
    # EAMPotential
    "84eaaa726700674665ce68001454a148a973358cb9161ab7efa180c17dc15d83",
    # LennardJonesPotential
    "7c3a329297b9fdf1a5d6a63d869e54dca435a9050411afe0c7e390818aaf7df7",
    # ZBLPotential
    "794d06edc4ddf56067bac16c847c192068395d955167cc02d5b5bfbbeeb95916",
    # MACEPotential
    "87436ae8b2d5dcfb51c049a0fd20c4114a926d74891ca9c70430b1c69e626308",
    # MLCalculatorPotential
    "0c5d59cb2e540011f4cf3209b26a0a3ee0f5f06315327048cbf7d6504b327ec4",
}


def checkpoint_source(source):
    """Preserve exact GSFE fingerprints for class bodies with moved imports."""
    # The load-time snapshot only controls worker reuse. Match the exact
    # class first so later edits cannot accidentally reuse an old potential.
    if sha256(source.encode()).hexdigest() == (
        "91b9008dde2dada1ccf3013ddc54bd9d2058c9fe1910854bbf66b752c44ed38d"
    ):
        source = source.replace(
            "        from ..workers import _mace_state\n\n"
            "        self._worker_state = _mace_state(self)\n", ""
        )
    if sha256(source.encode()).hexdigest() not in _RELOCATED_CLASSES:
        return source
    return (
        source.replace("from ..precision import ", "from .precision import ")
        .replace("from ..capabilities import ", "from .capabilities import ")
        .replace("canvas.potentials.mlip.networks.", "canvas.potentials.networks.")
        .replace("canvas.potentials.empirical.meam ", "canvas.potentials.meam ")
    )


# Exact source pairs for the import-only migration. Further edits must
# invalidate checkpoints. Model bytes and user inputs never use this map.
_PRE_SPLIT = {
    # Exact stage-one scheduler revisions. Only the evaluator placement
    # changed. Leave all subsequent edits and user model digests unaliased.
    # soec/engine.py
    "75cc38079f0f320c289cf1c162b35f7767d32448c3b307ac7bb792eeb29bd6be":
        "516f10ee984889b5286d9fc507e27f0b30e1217dad678024bda26a51047a2fd9",
    # toec/engine.py
    "f36fe2d0d96f8688db42a763240e2076e46f6f700bb4958e2011060db5fb4558":
        "772b2af6221a91c2d4487f7603cdda058fc90eb1646a1270a26e83996222cbcc",
    # tensile/engine.py
    "4e48c53212ca4ea374c3b55f2fdd91a32a7a4f401a9d8c7a14b72639b6a24849":
        "0167f080f80c27d6c6b9c0c5d4fb571442b912c205e3ee478500f29bea961b46",
    # neb/engine.py
    "f39896d4364099ff7161ad015301e0271a943c1dec433ccc4c39d8fe95dd8266":
        "c30664264f9aca4583d68443ebbd04b969e4f3ffcbe1162d46d4be300a77cc51",
    # sscha/engine.py
    "b971d349141dcd98e277d3c110fd8e91cfd7ed594f5806a59eff25bc9011c80c":
        "5d8de007b50ca33d78e3620a326a58eb5778fde8fca01f76b85a6ee23f774b8a",
    # potentials/mlip/mace.py
    "638ff45b535c7bd31400170b588258ad0383242d2b8608b6f1447c3686611208":
        "f9258de3c573a07b95301fc9d9dad3c9171a369b16f5f137b20decbeb49d0a60",
    # active_learning/engine.py
    "e77ebe64e9d905c45a883fb9ae9d3c9ed10b69e0e675e2a1ba74ae634520f449":
        "fc1eac84c40f66e53d46d547e32714655d462865f80ae931f79c7b3e4d8cd3fd",
    # anharmonic/engine.py
    "fd17273d3c3d171e02d3bac52371ef5cab20902b5d41a912d3d2cadd66b2b304":
        "8bfebd4d9482f4a9edec26850ac7f5eff62133aea9e2c5dc04349cef352eac4a",
    # crystor/engine.py
    "5636666ec02746e2914702c00e1bf90a16e8226493816f1a52d8fe5137f62135":
        "f110713a3ee4f251cc20e2d50f97e7edce886822f28f8057f8b35874712746ce",
    # eos/engine.py
    "c75d614d3d2a4271067a8a6d2320fad6e48f7008a4f54b2ef6140891b119814a":
        "cee3e79386593b856cfbd12175bba69c31b046161615f076e8da6f043ef89ad3",
    # gsfe/engine.py
    "69f54f69a73e5be4a1e97d813feef28acee0b8314d6101e5502cf6bd4e00ce39":
        "432c1ab12999661d3ec62e026e893a9f29da65539b6137c796c46d060b4b974e",
    # potentials/eam.py
    "d8d821c3b45205ef2f9008e8e8fd977f65aaf61512ce9d5c18a9a7865fb89141":
        "cde6717cbcd1995c97a291fe16c82ee65236f2ae32dd50d94a1286a6f0447de9",
    # potentials/gpw.py
    "0ea08e1bc1ddeda2e68a16a9c32097a9592917b10bd8df211a5dc41900daf054":
        "58a7a85d1d6a92e305d735fb91c6349dfcb190e41ef1dde96d4b64cdb0e6b87a",
    # potentials/lennard_jones.py
    "c0714bc15fee9eb6bb931072396cbce67f48a92ea7da0ececd09bfe4265fc8a6":
        "d657755e23ccdb605bb766caf3784517c38ed36a861febfb6fcdfe45512fbb96",
    # potentials/mace.py
    "92c4ffe68adee7a1c7e11bbf6faab329749613489bf95d8b863c1d7c505c2fa1":
        "71aae534be202c80a64fe98e5321160dab2b360f22983436d855d15a63f457db",
    # potentials/meam.py
    "ff67691002a233a23f385d56bdb98267f64de6e00de555c2e030cb9b0a9d35e5":
        "2b3a731792c8898bb0826844232c70e35166342d0a4726c0bf0c87848120b736",
    # potentials/ml.py
    "f33a39ef7e741c315285a2563a4251be5f981d1c4034d249823765f63fccec12":
        "8282f9575d4440ec063b2c67588c514fd8836f23641f88c01ee6c5e4d8f2cd2b",
    # potentials/sw.py
    "5eb3c3f3dfd4055503645b8f70db954396011f9077b0468861caa393500cf9cb":
        "3fc789bfb300d7302a87750d2a1de3bdcb35719336180496306b0a4030a8d58e",
    # potentials/tersoff.py
    "9874a57b1e2c00880754583943d3669145c47bac7e823b97fba7445da9d0c3f1":
        "a3ec1603c10249e3510633fa3fd6514aebbfee5c983d80b72c508c37bce31a1a",
    # potentials/vasp.py
    "7564ad92cc049fa6360cc5e0ea5257e5dc6f1c94303cebb24961ca1c5c07fd61":
        "59a6af1fc2d1422c376e72199c7653aa3ecc7de8064d7f34f46db1cb2a910258",
    # potentials/zbl.py
    "8ba10c6208387127ec2c5bc103fc6a7de61956ac9ab619723c7bcbad2e87ee03":
        "148ebc36bdcec3dcf8fe75d08f05acb308a755cfce245b10617d8f09d1fe8137",
    # segregation/engine.py
    "221288e4c1a7a3287da14ad7d8edfdad48fd5eec54b8a370a4cff80ed3e0f877":
        "cc9efbfd7c7a6a9f3ab18169cf0d445d68ab45f783b0e45e779e8cf204e70c26",
    # train/engine.py
    "013b2e6d66939dc0a4157c68008fd4b28bbc1da0c748d066df6543f5c21233ca":
        "22b43edc76401039bc8e5443f5254fbeab1ba2b51258778aa2081fdaa0c9babb",
    # validation/engine.py
    "e8165d4e74bebd5254b33c2b4082402f74aea777f2ab713de48c35ea73fee043":
        "862431a934035b11eb88117d5878a70306e80a6b607028bf88b38eb9e64b45b8",
    # workflow/engine.py
    "bfbb51467e2f1bbcc6e7e0c9712a27aa005b97cc04367fdd39112a665900207d":
        "cd0e7abbbc952931294c0057cc04ee35732bc33f177447745bd30fa31e2e79a2",
}


def checkpoint_digest(digest):
    """Retain historical fingerprints only for the listed source revisions."""
    return _PRE_SPLIT.get(digest, digest)
