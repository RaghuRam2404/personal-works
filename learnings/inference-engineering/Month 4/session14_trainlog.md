
# Basic Runs

```python
seed = 1337
batch_size = 64
block_size = 16
learning_rate = 1e-3
max_steps = 20000
eval_interval = 2000
eval_batches = 200
opt = torch.optim.Adam(params=model.parameters(), lr=learning_rate)
```

Changed things are put in the below corresponding config prints

## Run 1 in CPU:

```python
class TransformerWithOnlyEmbeddings(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.emb_table = nn.Embedding(config.vocab_size, config.vocab_size, dtype=config.dtype)
        self.position_emb_table = nn.Embedding(config.block_size, config.vocab_size, dtype=config.dtype)
    
    def forward(self,x):
        out = self.emb_table(x)
        out = out + self.position_emb_table(torch.arange(0, self.config.block_size, 1))
        return out

    def generate(self, idx, max_tokens):
        generateTokens(self, self.config, idx, max_tokens)
```

```
Config(vocab_size=65, block_size=8, n_embd=128, n_head=16, dropout=0.2, n_times=6, dtype=torch.float32, device='cpu')
Total Parameters: 4745
Pre-Training Prediction:
 oL?oU3DWgVSnktGGSf;;?o  f:zocGCJGG$GBHogCooc;GXEoCT;GmJGTDoDoWP&GGG;M;h$ofxfkGGjOGWzkfxmP3GjyDGBzj;phXWFoihF$kHG -GGjx?VVzm;pmr'V&GJVTXRvGjmRWm;RGGoiFzVP?MGX$Q!UGjF;GSm;AL;gG-YGjx
DUztocOVrWif fNzP,j;S?cGGoXHx;LfGSGfZBoRBD&oGfGoSVzPoBSkHxafX;;?oxD3ffBSGSmjuSA$fx;;Ho&NYxjJGju UVzmTVzPlD3SVs$suF$VVttt 

====================
Epoch  2000/20000 -> train_loss: 2.96778, test_loss: 2.97599
Epoch  4000/20000 -> train_loss: 2.58381, test_loss: 2.60163
Epoch  6000/20000 -> train_loss: 2.51501, test_loss: 2.52016
Epoch  8000/20000 -> train_loss: 2.48521, test_loss: 2.48854
Epoch 10000/20000 -> train_loss: 2.46837, test_loss: 2.48866
Epoch 12000/20000 -> train_loss: 2.45148, test_loss: 2.48414
Epoch 14000/20000 -> train_loss: 2.45150, test_loss: 2.48848
Epoch 16000/20000 -> train_loss: 2.45398, test_loss: 2.48415
Epoch 18000/20000 -> train_loss: 2.45803, test_loss: 2.48438
Epoch 20000/20000 -> train_loss: 2.45847, test_loss: 2.48612
====================
Post-Training Prediction:
 RAD I stok
Nuntrbly thispe wis anst atho, spe atacofarreppaied t or m mppy.
ANEThetharo wed paw, KERI le.
ARUSht ce lllealadiowem sellavigge t ewigherut br omowauritisst we id, my matanenthirout avimy res harnden wissl Harospe rt LLLo m that:
Y:

TIUKENI t;
BRourithes, the
Geisudestl totleinkisthean 


train_loss: 2.453227996826172, test_loss: 2.4846363067626953
```

---

## Run 2: Transformer with 1 block in CPU

```
Config(vocab_size=65, block_size=8, n_embd=128, n_head=16, dropout=0.2, n_times=6, dtype=torch.float32, device='cpu')
Total Parameters: 215489
Pre-Training Prediction:
 wLg-?GuTXjWGMwviHDDm!R,QvE&xaP,PCGnprDdXXfr-LQ?Wj:TssGHsjG-yCVYRQs?-mmuC-?,X!YHxICGbqQvxoITcNdjvmpJ?mCs3&uWrjZYW&nmebgL!'?;s?lSXTX!?aa,M?dXB!wIaRiXPGCQY;$c AgE-HBiTQwBx
ac,YNjYj
KvTzcamAGeIrW$ca:f!jTYb?k-cGnCUvw$!HYGO-bqqmqZauRNi,DxBzYilMCGkQCaYkC
FJp!CaFFBbKhBGNaCVQ&KyXfp
fcyx-KZ,'lPmYQRM?CtjPu
dmC 

====================
Epoch  2000/20000 -> train_loss: 2.03328, test_loss: 2.09897
Epoch  4000/20000 -> train_loss: 1.94474, test_loss: 2.05505
Epoch  6000/20000 -> train_loss: 1.89537, test_loss: 2.03799
Epoch  8000/20000 -> train_loss: 1.86806, test_loss: 2.00675
Epoch 10000/20000 -> train_loss: 1.84000, test_loss: 1.97704
Epoch 12000/20000 -> train_loss: 1.82962, test_loss: 1.98983
Epoch 14000/20000 -> train_loss: 1.81451, test_loss: 1.95663
Epoch 16000/20000 -> train_loss: 1.80994, test_loss: 1.95906
Epoch 18000/20000 -> train_loss: 1.80333, test_loss: 1.94933
Epoch 20000/20000 -> train_loss: 1.80321, test_loss: 1.93847
====================
Post-Training Prediction:
 CLAUDIO:
Thin than one sking
Toucry nur namina nother,
But thy so, tillow?

BELLA:
I'll p'ts friar wiss requestriburness faul
make ttled he!

WARWICK:
I do of your proming enderel,
Some, fort, feagins-bast breel,
Bescal, tendarriked of, in thou briment!
The tolll, I know he wiped.

LORTHUMBERK:
What 

train_loss: 1.6243995796596002, test_loss: 1.8022779842855734
```

---

## Run 3: Full Transformer run in CPU

```
Config(vocab_size=65, block_size=8, n_embd=128, n_head=16, dropout=0.2, n_times=6, dtype=torch.float32, device='cpu')
Total Parameters: 1204289
Pre-Training Prediction:
 B Bl&P?VdCr.gyfkloVSCqLIGeUUCecZHR
Y
LYt.qFCBsG$oB!?V?C:CBeXbRLwbO&pY;N:t!
s
:Yqr-YeFNG;sUWc'J!DsSB';
YzJ!S:XhAOwqhNxBYXRaCn;-g!y:LYfqqbZf;cGU!'i:A'JR,B$L
b!!V?dB
CsCVCHqs'RzFdBaL!RS$-!gYw$!l&;ahAv&MNh'!X:FP
sOLOLsB
ehOEw;deBo'p
B!oI-erC!lpE
euE&PgL&LFOvnd;bWUktm
.o;bxBIG!ttiBYzCe
L-
Lr--gykPseR3ixH 

====================
Epoch  2000/20000 -> train_loss: 1.95218, test_loss: 2.05649
Epoch  4000/20000 -> train_loss: 1.86564, test_loss: 1.99285
Epoch  6000/20000 -> train_loss: 1.81427, test_loss: 1.96112
Epoch  8000/20000 -> train_loss: 1.78492, test_loss: 1.93188
Epoch 10000/20000 -> train_loss: 1.76498, test_loss: 1.90115
Epoch 12000/20000 -> train_loss: 1.73845, test_loss: 1.92000
Epoch 14000/20000 -> train_loss: 1.72413, test_loss: 1.89733
Epoch 16000/20000 -> train_loss: 1.72564, test_loss: 1.87391
Epoch 18000/20000 -> train_loss: 1.70847, test_loss: 1.87421
Epoch 20000/20000 -> train_loss: 1.70208, test_loss: 1.87444
====================
Post-Training Prediction:
 Lusio, nair us is gentle it faitherisolved it counted Phosom far's mas wants,
But brothers
Deach. Bulies with my point to fair, that hath all thwho's surpst to the and it count to doth my dad as where, if haste hunge compessant of this sit his colderethem;
But thou quick; banish requirty counto come 

train_loss: 1.474833861504467, test_loss: 1.6830668900537928
```

## Run 4: Full Transformer run with big config in CPU

```
Config(vocab_size=65, block_size=16, n_embd=128, n_head=16, dropout=0.2, n_times=6, dtype=torch.float32, device='cpu')
Total Parameters: 1205313
Pre-Training Prediction:
 CLr'r.MAZAkzp-TEEwR?$nkV3k N
uAsEwAk3bZMnr;DhzQfKnWg3:.wIUUfsIfC'i?CkHAQpEcSVYm&MyWmeKlGEC!FEodrKsFq-HK miTI,&EMKMvF-C,szkPkHcCqUMOO LVvttt E' Hkz&.G$vRTL$OUb. EkUUVBb.FnCNzlmM&MFSZWItt;pCW;ykYi?L&eMXnMLkIW'FLszHz3CzFgtGynF&qZ3UKsItq-nrok
YJZtj
Ck$kZ.j .k$n? TnTIAvCtY$DMblaDQ.?VPnPyM!pZzpfT kxRFvZKs 

====================
Epoch  2000/20000 -> train_loss: 1.69067, test_loss: 1.84991
Epoch  4000/20000 -> train_loss: 1.58813, test_loss: 1.78175
Epoch  6000/20000 -> train_loss: 1.55212, test_loss: 1.75892
Epoch  8000/20000 -> train_loss: 1.51912, test_loss: 1.72113
Epoch 10000/20000 -> train_loss: 1.49674, test_loss: 1.71550
Epoch 12000/20000 -> train_loss: 1.49768, test_loss: 1.70222
Epoch 14000/20000 -> train_loss: 1.48223, test_loss: 1.69743
Epoch 16000/20000 -> train_loss: 1.46478, test_loss: 1.67535
Epoch 18000/20000 -> train_loss: 1.45622, test_loss: 1.68411
Epoch 20000/20000 -> train_loss: 1.45500, test_loss: 1.68014
====================
Post-Training Prediction:
 WARWICK:
I may, come, let me trumpet live in anshing senate; another,
As stay 'pain to larmoursius,
That heaven for to pass that
Accused you death,
How no tempositicular his hailims,
And we cannot make her yonder, his accuscompany.

HORTENSIO:
A rull, and the given yourselves?

DUKE VINCENTIO:
O, le 

train_loss: 1.294147203091105, test_loss: 1.5558756106627096
```

### Run 4.2: Full Transformer with modified learning rate, grad clip in GPU

```
Config(vocab_size=65, block_size=256, n_embd=128, n_head=4, dropout=0.2, n_times=6, dtype=torch.float32, device='cuda')
Total Parameters: 1236289
Pre-Training Prediction:
 ,BcuZ't!iXbhn D-S$A;l'yg?c&!FOxsAOaK'!UbwFixn: MEOLyaH'YMUIcs'Brx;jMW!?FPRItWRSzx:bvk
.tmIBCohfA qMntRDm'W
nAcaO
mCLfzd;a:bF'N!.yjD:LK'ngqYGPihrvH'!KaGQxRbMhB3VxC:zyak,;nxfSbS;MFHAiS'xiQQ.SvvRuOna ,jwfdFg: 3-Sz;Tmz'?cA'KhkT bLf3u!vbFDtucZ:HMGi?bELr3S
&mIhxK'ePRcADuXMNSPFd: aG.?zGSGqdF agM. vOwhnngb 

====================
Starting Loss -> train_loss: 4.30750, test_loss: 4.30961 , in 11.42s
Avg of 20 training time is 0.09 seconds
Epoch  2000/20000 -> train_loss: 1.43261, test_loss: 1.62710
Epoch  4000/20000 -> train_loss: 1.28178, test_loss: 1.51013
Epoch  6000/20000 -> train_loss: 1.21078, test_loss: 1.47510
Epoch  8000/20000 -> train_loss: 1.17202, test_loss: 1.45672
Epoch 10000/20000 -> train_loss: 1.13813, test_loss: 1.45398
Epoch 12000/20000 -> train_loss: 1.11192, test_loss: 1.44099
Epoch 14000/20000 -> train_loss: 1.08970, test_loss: 1.44574
Epoch 16000/20000 -> train_loss: 1.07232, test_loss: 1.44173
Epoch 18000/20000 -> train_loss: 1.05723, test_loss: 1.44534
Epoch 20000/20000 -> train_loss: 1.04970, test_loss: 1.44442
====================
Post-Training Prediction:
 T&&CES:
MERCUMION:
I know we all: Angelo.

SLE:
WANTIUS:
What, so would you have, how must draw.

MERCUTIO:

HERMIONE:
What you have half in beck whom well?

AUFIDIUS:
Well, what say you speak? what's you have?

POLIXEN:
O wretch:
O, you old boy, I will devish you of you.

CORIOLANUS:
If you be good 
====================
train_loss: 1.025724527681076, test_loss: 1.4233292026766415
====================
147.14 tokens/s
====================
Post-Training Prediction:
 CAUTwo&:

AULLAhusband
Are:
I am bottles of to gladly; we have deliver'd now,
Make your voices, we never infemitocary
Beholding to me a work.

LUCIO:
Do not well.

ISABELLA:
Camillo?

ANCALUS:
I would stiff were her, for he as young up,
Deserves you, speed finisher.

POMPEY:
He had separed; a champilied nobly base real to that you
To hear it him, which I will be silen; and to hoot
For your gret be seat, my friends and jest,
Are I said? fear me speen'd the villain;
I must do't, and no less, even of his mere orators'
Put finish'd;'twas three my shamely is no
pity: or any an one offenced, and
the grass and is purse would have warm.

First Huntingstard roog; I'll know him;
Sixties, seems that Henry hast won show his wife:
But,, sulles, but thou art to lost? lords, else 't.
Because thou hast liberty son: 'tis in thy queen, yet
you made as half some your brothers things heart,
Come do your voices are strenged in deaths.

Lord Warwick, Bluest of your lord,' hast they rail,
Mo be procate ungrateful guzred revenger:
Hear me not sometime, most knowledge thyself!

KING RICHard, cousin, Lord Hastings, doth greaters?
And, art thou myself? teach cance mote, and forget
Make death, time wash'd worthy to be issued.
In this confortant the bark precious men
For we many-days good uncholent;
So many sister and forth pelesaus gross, norward sliligably
A freshoor, who opposited ichard shuts!

DUKE VINCENTIO:
Nay, good stay; I trike!

ISABELLA:
Good musician:
If tie comes be reaceed and draw not,
But else thy private sceptre hate foil my valiant
But but envious man'd act.

DUKE VINCENTIO:
Therefore, as must are stay mine own impossible.

LUCIO:
By my thought I have no man's unto past light,
My conditioner: more that doth calamour
Than mine siving pasture I would much.
But, as I did never hear the stocks we have your bastard,
Go to his way: and without a whole peoplant
Ay, every woll calumn me;
Do bitter to knowle seel knowled sistily,
Or alburities to none but as welcome beforn
You, gracious, as true -in that one,--once.
Who's the number, who borought mercy?

Evenses her will to woo't. The manners good
sever hath terror to a crowledge from her napk,
As a might the stone whose good and life and weep
Her news, and theu upon that thou war'st,
Though every blemiss--
By forture I am glad by heavy unlike proofs,
To make me as let have interrest!

Murderer:
The curseding are a glory!

HERMIONE:
As Stinnally Meamenes, Jeron how two word:
I am offend thee that Angelo.


ISABELLA:
Are you in voices for strange,
Or; but there I know the queen,--ave you a cord
And them as one you to win with your gross,--
Yea, he wook meets and he'll seem'd him in the
labor.

DUKE VINCENTIO:
I chose no soon. What our carel to your queen?
I would find you leave you, good day but be no married,
And you do remember I now; but that this
She's family have made in this the witness of this
Brother'd such a man as a glofs over his mortall.
Come and tell solemn ape witherites,
A white honourable debt: he should speak a sight:
I mustle it in grief cannot attain.

POMPEYCUS:
Ha,'tis to thembrageth!

AUTOLYCUS:
Well, Vaughan, I do not:
The issue.
You was the means of you: my mindset,
When the gods do not seem the world to bite throw,
I slept honour.

AUTOLYCUS:
Hear, dispatch, my lord!

ESCALUS:
I do know my grace my bosom, better your deed;
Have been in recovery, my lord, he carefully
For so long on peace; let go him hither from us
In a oath and hour by these typolicy
Will nole clost like inventurance,'tis for one in
this brother. Ah, is the advantage to many yout-faced!

BUCKINGHAM:
What holy mother?

GLOUCESTER:

Pord Gentlemen:
How be a brother beseeming?

CLARENCE:
Many hangs it dones them on him.

KING EDWARD IV:
I come to sure all to us child hold me,
And yet he died me now often,
And uprowed tread his patienherite.

KING HENRY VI:
I love thee take in this poor Juliet.

KING HENRY VI:
And if thou far here, thou hast next'st violent.
O Duke of Wifshire thou couldst name in Sienor king!

HENRY BOLINGBROKE:
O Abhorsock, father, gaitifiels commit myself,
I would under fear the wild of Edward am spray;
Te Lord Werdward with Angelo's face,
To bring it for any hand, as is nurse, to pass
Then and his still together hate suppliance.
What open the Duke of Norfolk, with who such
As I am for lions become and end
With suspiciety beggaret; on me so gross above,
I leave to be three an oath man in thine in other,
And by noble times to look to Rome years,
That ragonst sors at these helpers,
And leave me learn so call us happy.

JULIETES:
And injure
Lament and bull stumbleg is patient, I'll take our face
As firles to the other here
Of the returned blood
Than to be prroporous.

DUKE VINCENTIO:
Turn temper, what, take the king's bounds to Lord.

LEONTES:
Familest, I unchurp'd nighty.

POLIXENES:
Thou must shouldst well speak.

PETRUCHIO:
I remember then; anciently, but hoot to till
For this indeed and lady, most virtuous spake.

HERMIONE:
So is, my lord:
Make us desperate
Dost temper to the large accordial sum arms,
But, he is as cott, is never proported well,
With prince and contell'd men's Duke of groons.

HASTINGS:
Lord from the kingdom, kings me in my tear;
Even with many winds make bore this brother heaven
But this helm flatter, but but night;
But kept, help. he queen, our first, Aufidius entreats;
Dear keeps at least you have fair, since our fift
With sport thunder: became. Soft, seek the heart
Are heaven another left much deserved no other
Sometime still some perish than peputed is not
To plut us on mine, soin, or, how from his brother,
In to encountervers of his head, and calling,
And 'tis the joys of us, and the more of mine
That bitterly habit in his unto his lie.

RICHIDAMUS:
What, I will live there is too much king;
And, in truth, till I believe it? is in anger's
Oft the pack of your hands, and every nothing
With such a read of day his rheum.
Speck now to Cate's to-night for us, Northamph,
A grantage o'er more.

First Senator:
You know them, sir, good.

ANTIGONUS:
Who changing it?

SLY:
Ghost tapster.

Lord:
No, let us in goodly
Underseity and redfully not; O shall that anthough
My life, who would it think it our sistering,
I could speak for an hand; behold it sin,
Our dreacherous lips, it most manaper mand,
Tell you knowest can proace of the proof;
But his temples being of lighwing king.

DUKE OF YORK:
Son save the free son for the child,
And be entering stick on the daughter Angelo
Is justifion'd Richard come all.

LUCIO:
By God-queen, two orators.

EDWARD:
Thus time of men's kings and kind thy grandering sheets,
Thy open house will teno till gross on thy dear.

PRINCE EDWARD IV:
Suppose your Clarence! and, I hope not,
But here we covet my thronging king.

LUCENTIO:
Then bid you are abused by oath, with Snowness'd.
Why stabb'd remember of methinks the bliss
Our coveasking flare to making himself
Heighbind the sea of swords that he loves him;
That custors have sey got, or unto heaven!

RANCS:
This for further's unaboracusness supposed
With tinexon commissety all the tonther's leversa.

RICHARD:
A father: I hearl the beast of eagle,
And make me leave up it shall usurp us to him.

GREGE:
I mean, fellowled with a most doubt;
The avoid of his mads.

POMPEY:
Tis'd a Dorset, I will have we as become as sight with
Some justice of his society did, would darkly think
We fear and sleep: their ways are proud, sweeted,
Sty nothing a kirt o'erthrow their causes;
And if thy tear worth winds that lease hath got
From feasting up an Helmione brother,
Than be patiently scurcy: but the heavenly worse,
For I slept at many in haps, may thee as deadly was:
Eof to the good hours like soldied well,
To that'st thou wish'd me in and rare!

RUMEO:
A pearl, tempting it the mool,
To sworn with their oath and men of medt.
The better the new of TiF York you slaw in ourself!

RICHARD:
I am Angelo borrowing there,
One an rightful name: I proud government shrile
Else thou a par seen thy temperance. Thoughtst sweet!
Come, resolution, true attend me to take
your money, and seeking that to your vanquers
fastic of a heartsic man stood too:
I have ease mine acceptivation of my power,
On light hinest fective marcy: by guilty;
think I laid by what never, since, I know not
Of shivalish have pierce or yought to lay:
But whither time his part is well not reason to her
After her our state, he being rebedien.

JOHN O EDWARD:
Ay, sir, I will know came King of Gloucester.
Seek up, my gracious lord, love it your mouths
To wrongs above the muting, I lightly work:
Mine renoon
Is yielding i' the sea and mark that did
Their will change to many humours;
And I shall ne'er no grandat doth command
Two hour their perigmant on the otherbs king,
By no man partly fish, and at the hangman more
That sick mean, and nothing, to make aspite
To four allest your greatily. I'll give you against the tiding
For present terror. But, that I tire in the case
Of that he five blushings' recompening blushings
With tcoppanience to my some acquainted thire.
I have made me, sith myself and unfringer,
Which was yours for us, to make to the issue
He sends it him. Alas, we will think, if you are
As day, my greece greetings music short,
He lively entrolled loud timeless winter'd with
Made any woman wither there where you make pacture
'O, no, sitiify thou, and make some about the
roversly ease of a chair! Farewell: and, in gell of
thine one indeeds, but not posterity.

DUKE VINCENTIO:
Nay, do you no cear
voice honour, despition with us and farther; confirmed
Unsweat when he, entifien young revengeance.
3 KING HENRY VI

SLERCUTIO:
Soft sovereign ne worthy fair, they in.

DUKE VINCENTIO:
O, be he content, there was the day;
And I shot aspect it from
That shouldst not get down you must.

Provost:
No, get you too, my Lord Angelo:
But, no, on my master: you'll have much.

Provost:
Sir, neither, you can it.

DUKE VINCENTIO:
We heave do,
And so unless unto our usign of yourself honesty,
As so you no know what's news swears
Should pose then about lookes unto the n 
```

## Run 5: Full Transformer in GPU with much bigger config

```
Config(vocab_size=65, block_size=64, n_embd=256, n_head=16, dropout=0.2, n_times=8, dtype=torch.float32, device='cuda')
Total Parameters: 6359617
Pre-Training Prediction:
 GONG
KaY.q-GG3AMHW?O3NWMaPmxZmE,W$3G$OYTwGgkt-BLxGt-3.ELIBypOgZxYGYnIT'FPf-gGnk;RdW$L,
GqXuduPUdvGY3G,v3Q:gRKgGtGzGzgb'mgI,BGRFMLKaTS3tGm myPdToRPeakVewnZQdYLYLYv-
M&Z'UobJGFkY?LdM3mdkmv
s
SMED-bp'XLnVYLLGY3PaZPLEv QGgbAQgm,PRqH$Mx$OOdePnLkuqY3ULinY:Y?GJgMDaEE&ZbB,LHY3nWhn$WkPGZQDb:khU'LkOdZhPmPFPUB 

====================
Epoch  2000/20000 -> train_loss: 1.35808, test_loss: 1.59834
Epoch  4000/20000 -> train_loss: 1.24220, test_loss: 1.53502
Epoch  6000/20000 -> train_loss: 1.16712, test_loss: 1.56718
Epoch  8000/20000 -> train_loss: 1.10013, test_loss: 1.57191
Epoch 10000/20000 -> train_loss: 1.04546, test_loss: 1.60496
Epoch 12000/20000 -> train_loss: 0.98855, test_loss: 1.62517
Epoch 14000/20000 -> train_loss: 0.93262, test_loss: 1.66230
Epoch 16000/20000 -> train_loss: 0.88314, test_loss: 1.69691
Epoch 18000/20000 -> train_loss: 0.83562, test_loss: 1.74036
Epoch 20000/20000 -> train_loss: 0.79953, test_loss: 1.76639
====================

Post-Training Prediction:
 ANCHMOND:
'Tis like to me, and I would they well approve
What they seems against the close nobility,
Stand to one what bween out within; he'll come.

ANGELO:
We see that you do admire. Hark not you, sir:
I fear, so loved his cupbject, herself
Glip me with a great ballance or punish.

JULIET:
Your kn 

train_loss: 0.6445302427799198, test_loss: 1.7738325175680605
```

10k output generation

```
Post-Training Prediction:
 MARCIUS:
No, not a worthy sin.

CORIOLANUS:
No more eyes in thee; through the boy will pay again.
3 KING HENRY VI

KING HENRY VI:
My care I have wrought on by the wall!
Dost thou not write thee?
Dark not! much damned goodly Gaunt comes!
What, dost thou set again them, that would not do,
That is in the rites of love. The time is time
He whiles or shine to be of supremetite!
By each hope, myself does need of me;
But so, that have, my gracious lord, you'll to give him veile
That you to keep in me; and it is not for joy.

TYBALT:
He, my lord.

KING RICHARD II:
Good night.

ROMEO:
Nurse, do not away.

Nurse:
I come to thee and tell my lords, for my love's opinion,
A very flourish of the County Paris:
But, there's a felt of it!

HENRY BOLINGBROKE:
Servingman:
Nay, then dispatch with my hands.

First Citizen:
Consention to you, and to have held you bear
A knelling wind of tears. Come, let us go.
We are swear to thee in particular words!
What men have to saved this, for 'tis Tybalt's day.
What, in my remembrance comes my son?
too famish, the Earl of Wiltshire, Buckingham,
My mind weepingly Richard; who, now will I learn
The which in grieves like state she was not in them,
She dares asleep, methinks, not love's shade,
As he's left on him as proclaim'd and for appetilent,
Sleeping, the sound upon oo, and not one day.
He is already: there is he is a prince man's wife
To sleep on me: sooner for ourselves, our sake
Shall not lie in their true than an ounce--borough.
What, now, sirrah, peaced be run at the leeting of
your mind; what dost thou think that I know of, sir?

ELBOW:
At any title have we see thee safe and speak,
Thou liest there so in hell and take,
And yet my brother sleep the boak of me wrong,
And thou, weeping all to each other'st from hand
Or how remy sweet blood that ever was becomed
curt'sy. But as a model
That ceets in't, it should not die doeby.

First Citizen:
You must not suffer me; let me like a conclusion
That could be divided our complexions,
And who should be glad of Tybalt's death?

Father:
Ay, my lord.

LEONTES:
I thought it stay there; is we both to beg,
We shall be no power in particular shall
Be wear it not to do them ere stands between us.
But say, if you to do rust you this monument.
Be it is possible eye I seem the short
in stufferies: he was fast sound a princely gentleman;
How fares the loving tongue? Our art thou king?
To met the hour of that worthily may jest.

SLY:
Here come in the field budget, do not swear;
For 'tis a thousands when on'trust
You are thus wrong'd, yet, and not your knees.

BRUTUS:
I am their faults
Upon aught upon yours, shed successful budge,
For fearful soon of such mortal times,
So several proud hearts of peace and peace
Eternity to the ground.

HASTINGS:
What, is he born?

HASTINGS:
Unless a word of tune cannot scarce the hearers of spring,
And interchange on the cockatre of a dale.
For Warwick, I am cursed thy smilest head!

GLOUCESTER:
I give no consort unto thee; led them home:
Are the gods believed, used, to the league,
And for what once comes the right thou speak'st the way
To cheque the flower.

Shepherd:
There is a man of much coffices: then ask I it.

VOLUMNIA:
A shepherd's daughter,
Your wife's son well, my methinks me was unproperly: great
Dost thou turn us to our hatred by my will.
I wonder at thy leet, thou art a very choice of old
testimes, I have something nearest of your impediment
being a grave or man, of careful business, speedily,
I would not be likewise the very fool
Of ceremony: what devil he unshear'd
We are used, we must certain.

LEONTES:
Nurse, stay you, and bate
The senate of the other aery! Tell me,
He that was at Pame, at the insult hand;
The rights of Aufidius sounds as well as York,
And is in the day more behind. Me of you, sirrah.

CAMILLO:
I cannot coward her: I was contract for that being
general, but that, in a character they quake.

ESCALUS:
It is another superfluity: power you have King Henry's state
And lie still what doors report hath dislain'd.

ISABELLA:
O, let me be in me, they are gone.
You fetch me the prince, and not on earth.
There is or banish'd up.

STANLEY:
They tell me what I dance he.

YORK:
Not an idle sense; therefore comes thy words.

KING RICHARD III:
Because the time I wbray now?

SLY:
I know she is not privy: but for ourselves to gladly.

GLOUCESTER:
Now, noble Lord Hastings, neither the deep-revenge
To staal and form and foes, as courtiers,
So fights of change as many wounds together
And be that know my state to give a countenance a
one.

COMINIUS:
Neither, do not no rest; and, for the time,
To whom it please so hell, he doth continue
But stern him nature that honours of this blood
Can rid their number voices?

First Citizen:
Ay, and fury from the gate, perfidious and solemnity.

Volsce:

CORIOLANUS:
Nay, but they
noted us put us to't.

AUTOLYCUS:
Sweet sir, unless I convoy awhile to you all.

cLAUDIO:
Pardon me to seize it up, Bianca!

ISABELLA:
Hark, how I know our master is a corse?
What are you in law in spite of blood?

BRAKENBURY:
Lords, come, leave us to our service.

HASTINGS:
Why, what noise?

Gentleman:
Alas, proud-hearted man! they are not yet up,
That I shall come with him that I seem'd my love.

LEONTES:
He is not dangerous deed,
To find out the frozeness of the people's time
Worthy hours on the danger of my sweet babe,
And almost above the state to be in my counsel?

HENRY BOLINGBROKE:
I never was so despair all to Henry.
But he, gentle Paris; come hither, God--God-den he is;
And avoid your part to stand no friendly rie:
In himself have not he chided the hairs,
Makes me briditings of reprieves: they are not
To use himself and to weeping, if thou denied such
That chiding the stroke yard, as is it in love.

DUKE OF YORK:
Wtay, that's not yet again be executed,
Even for the moy of your foes,--thou must help me all
To take on my tale against me with practise.

SICINIUS:
You have to see the news indifferent years,
And by other knave I wash my humour not quickly;
For thou shalt weep, whiles I let me hear?

KING HENRY VI:
I met thee proud my son for this living love,
And might thou live me with a lady's keeper
Before her accuse thy other's lawful eye;
Poor queen and left thee: but at thy name?
Thy state thy state and thy lands too soon,
And, for this time thou know'st thy curning,
Say thou darest, that thou mightst think it have long
A tie thousand days good night.
Dost thou know thy name?

CORIOLANUS:
O, field!
I know not, that; that hear me speak not at all.
How comes the stone strange who looks before the gods
For me when you pass, persuaded with this rage;
Holding on earth, what mannerly, if heaven clear most.
O most gracious prince hath set up a downfall'n?
This doubtful stretch-male peace in eternal piece
Of the deep sluggar haste of the two kings
More form than an outcast: thankful injunction
Whose hand many hearts home feeling; I will undertake
To comfort you, leaves--gay, counsel me to save
A bloody successive business than you and
Desires not, but not the king's burdenner. What
is here here? all places our city?

Second Senator:
Come, lead: what answer you that have ever I pass'd?
Under yonder person any judge by lies
Than you are rich, then yet in our complaint
They're celebrated to their sulphurs hearing to their
conquests their bits ench open of their cap, I may talk of me;
For then I have thought the sacrament
To what I will understand;
And will I confess to them at my battle.

KATHARINA:
Then she speaks the lightningary let
him hence; go with me to Pomfret.

PAULINA:
I must be goken at your weakness.
Pray you, as banished well--to why deliver
him you then in any but things not too.

ESCALUS:
How have you to bridle the east and course,
Provided supple and full of ruth:
I never see the doubt of thee; how if it be,
Let them withdraw us her passion strange.

DUKE VINCENTIO:
More of your good worship me in all.

LUCIO:
Marry, with a vice?

AUTOLYCUS:
Come hither, stay; I trust to your reason.

Clown:
Good elsewhere Marcius worships, are yet unapply their absence;
For what you are, for our affairs, steel flower.

AUTOLYCUS:
Thou hast sworn how I to be to begin the people?

SICINIUS:
What, stay him, down:
If thou dost hear him speak.

SICINIUS:
This doubt he:
Meanings that we here untainted: therefore, if he could
tell us alone.

CAMILLO:
Husband, Clifford; and though I
heard the vantage of the King of Quoint instance where
We shall entertain them at mine, of yourself!
There she rushes me at your execution?

Second Gentleman:
Why, sir?

CORIOLANUS:
What, swallow?

COMINIUS:
Get you awhile.

First Murderer:
For 'twas time to make the seal, something should
See how that makes beauty her breath shall importune
The sequires of your issue forbear, let me see
Within my mouth being mean best: like an unspeakable voices
If he instance were foreign vanity, I am
Sh thou art roar'd with after than this secret babe: his blood
full costerity, grandam, being the properous
self, which is as like to find by ignorance:
We cannot tell you what he twenty could but soon.

BUCKINGHAM:
Why, so he that his tongue must not live to-night:
But by my troth doubt he would not each borough.

JULIET:
Nor nine how to be, take her hence to provide
Some of doubts upon.

ANGELO:
Stand him not; so:
I'll in peace and place the form of joys.

QUEEN ELIZABETH:
Thus desperate, that canst thou be Rogero?

ROMEO:
A caitiff unto move it, I
Shall bear the aspiring to her kindred's blood.
But, my gracious lady, let them very feel
For them, and though it then cursed I was to find,
And lie thee withal so among their seeming
That may surfeit us: let us have not supple me.
I undertake it, stay we so unburied,
Is chief as the fat deep in thousand storms,
There is any change but so much blown soon,
This prattling the moon lieutenant should
Upon my teeth is hope the golden of earth.
Camillo on, or wrong? or a pair of bleeding-war
Richard doth that kind of sheeping queen'?

QUEEN ELIZABETH:
But neither take my gage, by the earth too growth,
Makin 
```

## Run 6: Full Transformer in GPU with much much bigger config

```
Config(vocab_size=65, block_size=256, n_embd=256, n_head=16, dropout=0.2, n_times=12, dtype=torch.float32, device='cuda')
Total Parameters: 9563713

Pre-Training Prediction:
 UnigCm-&g
MYU'AZMiNelQy!G
WTQ$pi$$JYw$Gwi.
N'Q$S$JDDG$rM'QDUQiML$M
PRDMJBIi?$$Hn,Hg.N
SDQQ$nryNHJPJP.JmgN?iUmTaeiiwQYQM-.
EpMXvjiSN&QoO?Ec-xgiSb$,cLWyBPM'zLLPy.?E
':TPniJHJy
rHw$PsOJ?D$Pf?$fIREAel.l
zpU$QA.,'jPi'eoN'y.ely'xoRiCdyDBiwUyMizSbj$olXD&pw$Zz!DkDiyPDhZBlo
iyaZfPZv?W
zyKltyjKwPJg
SwMltn&M$k 

====================
Epoch  2000/20000 -> train_loss: 1.18762, test_loss: 1.51546
Epoch  4000/20000 -> train_loss: 0.86109, test_loss: 1.60361
Epoch  6000/20000 -> train_loss: 0.53219, test_loss: 1.89330
Epoch  8000/20000 -> train_loss: 0.31340, test_loss: 2.17587
Epoch 10000/20000 -> train_loss: 0.20405, test_loss: 2.42936
Epoch 12000/20000 -> train_loss: 0.15749, test_loss: 2.57419
Epoch 14000/20000 -> train_loss: 0.13749, test_loss: 2.74598
Epoch 16000/20000 -> train_loss: 0.11829, test_loss: 2.85064
Epoch 18000/20000 -> train_loss: 0.10989, test_loss: 2.93721
Epoch 20000/20000 -> train_loss: 0.10237, test_loss: 3.03456
====================
Post-Training Prediction:
 Clow:
Ay, a  you and called no further, shall
be so lean as even that I shall show jood
As the ring.

Clown:
So princes, let us go toward the name: come, for we'll put out the
shall for him.

Shepherd:
Son, to lay my knave's unrest, and I'll deliver
Myself your loyal servate.

AUTOLYCUS:
What a pack 

train_loss: 0.013199449772602087, test_loss: 3.209167947440312
```

10k

```
Post-Training Prediction:
 MPOMPEY: sir, you are gone aboard with the
garner, a very strange of a fellow, and sir.

ESCALUS:
a bawd, sir. This is that a law matter; and you see
this a morning who than any man of you see the service,
that art thou change of his friends. You are a pilot
now, this news is respected with me roses of
the stand courtesy.

Provost:
Pray, sir, in what?

DUKE VINCENTIO:
In the delaying death.

Provost:
A lack, how may I do it, having thee,
good news since it in the next room in.

ESCALUS:
Where have you been?

JULIET:
Not speak in thy mind, but that you have
Mistored his peace to a command.

Nurse:
I'll dance bands up.

JULIET:
And thou art not quickly will be left.

RUTLAND:
To whom question rage about thy fiery word?

CATESBY:
Ay, my good lord; and that is Tybalt dead,
But that thou slain keep Tybalt me to ask.

LADY ANNE:
I hope so. But, gentle Lady Anne,
To leave this keen encounter of our wits,
And fall somewhat into a slower method,
Is not the causer of the timeless eyes doth three
Of herds, his princely evil dram perforce
That which thou wilt perform my bidding thus;
And what I speak, I shall breathe my oath
To this my fair beloved: therefore, I pray you;
And spur thee to the house of York as much
To the appellant duke of his eye.

BISHOP OF ELY:
Be commended in the faults.

FRIAR LAURENCE:
Who bare my off well? Nay, I say;
And there's my heart so long as is mine:
That I was brought you forth. I am in argues
To give my part than I have in this blood
Wherein thy father, and thy aunt which does me
By him those shall be my dearer service.

ISABELLA:
To speak so indirectly I am loath:
I would say the truth; but to accuse him so,
That I may brought my heart with sorrow's use,
And where the blood we have shed do,
Or like the man in counterpoise to hell!
And let the nurse lie Henry beart's palace,
And takes her with the hand which grieved air.
And who said these sorrows Tybalt?

BUCKINGHAM:
Think you that Edward hath deserved from the king.

GLOUCESTER:
Madam, have colours to me all this:
The Earl of Wiltshire is true with all due?

BUCKINGHAM:
No, madam, you come; therefore came you hither.

PRINCE EDWARD:
I beseech your grace to pardon me; ay, if you
Write not yet, rend not to repair the realm;
And she, weak her hence, and many thousand grains
Are dried that Plantagenet. His answer
To your way will, the two ause and kill'd.

LUCENTIO:
So great Lord Angelo is here
But since, for your son,--believe it,--
You that will call a mystery rats to prison
And bid the other turning enterth.

Provost:
A bawd, a bawd, a bawd! so ho!

ROMEO:
What hast thou found?

MERCUTIO:
No hare, sir; unless a hare, sir, in a lenten pie,
that is something stale and hoar ere it be spent.
An old hare hoa!
I have here eye since, and I know not what:
is the hand and I have thee, if it be?

GLOUCESTER:
He's return'd in sorrow; and for wom it cannot be
To tell the crown me that a more can learn
His eyes uncourts the pity. I must confess
In these poor hearts: let them have made me name it,
And so oft a ten of my mind; not all
For your desert measure sweet dossels it,
And that to accuse the appetite and a
hog upon your pates, as that does maid
The greatest soul in the beauty of York
The worthy gentleman did lose his life.

JULIET:
A comfortable friar! where is that dangerous
to express him from the table and earth
Hath thwarted the gentleman, and a sun of
cushion, or to be entertain'd in the bower and heart
The shady curtains friendly hours of aulber;
That we did inform you to no man
March on to assist well this issue of you.

CLARENCE:
No, fellow, upon the state of arms:
If you have been in hanging, lances rice,
To be the aim of your shore ready as to you
Do this charge my soldier. Go, take your leave,
And fetch your finding soon would do little let
Than when my food for can he so min.

LUCIO:
To save him, Paulina, to what the queens have
Shall have judicious in Volsces,--and bearing him
Since that I do utterm your words. But, cousin,
We have a league till the manner how he found
The rest of you; that you must dance.

LUCIO:
You pray, sir, we have all the like affections are
All the treason will she you on the faith.

DUKE VINCENTIO:
I shall, sir.

LUCIO:
That 'twas time enough, and I take it prison.

DUKE VINCENTIO:
You are not, till thou the lady that is so him,
The provost he may hardly of his country:
I receive the sky, and defend the hour,
As if he depart me at the open his find.

HENRY BOLINGBROKE:
What says his majesty?

NORTHUMBERLAND:
Sorrow and grief of heart's lawk to the old
On me, let him kiss his pilgrimage;
But let him subject, stand as till this suns.

WARWICK:
Nor now mine change thee to thy charge thousand,
That life to be tell thee as night.

KING HENRY VI:
Here comes the Lord Northumberland:
To say thee, and to thee and this boy
He should have brotherling that all the lands.
The sad keeper they have shaped for their life,
And spring not on the party to my foe.

KING RICHARD II:
We heard you say and had thee, I think and there:
And how cheers my husband and her father's fault!
What stretcher Henry and resolute,
Resolve me our soldiers when you were boys:
You were pretty lordings then?

POMPEY:
To your good counsel, sir.

LEONTES:
Why, that's no matter.

POLIXENES:
This is a brave fellow.

Clown:
Believe me, thou talkest of an admirable conceited
fellow. Has he any unbraided wares?

Servant:
He hath ribbons of an the colours i' the rainbow;
points more than all the lawyers in Bohemia can
learnedly handle, though they come to him by the
gross: inkles, caddisses, cambrics, lawns: why, he
sings 'em over as they were gods or goddesses;
you would think a smock were a sweet grave
As what a lady lies. You must live him:
Thou art first to court and thy brother's son
Should be unroll'd the field, and threat this present,
So say 'Sir, no going.' Verily,' be so,
The justice of your honour in your hand,
And here I had corrupted with my teeth straight
Unto my heart; and what I cannot,
Myself a gracious pleasure as a little:
Heaven hath had a sister, by educates,
And frail shortenly he will break his grave
And cut off the world.

GLOUCESTER:
And did not so,cupbraid the prince
And lay it not as it lives nor was the faults,
Nor as contradiction as true,
To study as apparel each cuckolds;
Which repetition, to the hazard cut
The more of a man that I would wish
You had rather on the luke refust there
Of this troucher, send the mark of remove.

BENVOLIO:
I am, then, will it please; but I had rather
You would have been so title of your throne,
To make a body of an ounce.

MENENIUS:
Well, you are the absence of my imprisonment.

BRUTUS:
Not a fool; if you can bear, you have not
joy only that great censure in this world,
To save your life, I'll fill your fortune with me.

JULIET:
I did not keep in still matter they shall;
I am not the morning to keep in flower.

SICINIUS:
What do you this?

MENENIUS:
What should I do?

BRUTUS:
Only make trial what your love can do
For Rome, towards Marcius.

MENENIUS:
Well, and say that Marcius
Return me, as Cominius is return'd,
Unheard; what then?
But as safe, the end of were day's tongue
Should be as we as haste, sir, to use it,
Shall be honours, or in that world,
Which, by the sign thereof was to be;
While valiant is it, and, I do not purpose,
To have no supple thousand flatterers.

GRUMIO:
Why, what should we say?

Second Murderer:
I would speak with Clarence, and I came hither.

Second Murderer:
I would speak with Clarence, and I came hither on my legs.

BUCKINGHAM:
You cavil, widow: I do many part,
To save your minds attend and citizens
Can your executions.

BRUTUS:
'Tis this news
I mean not but the greater for the people,--

SICINIUS:
He shall make
What tribunes lamb his tongue.

SICINIUS:
What is this?

MENENIUS:
Why should the temples speak blood?

BRUTUS:
Where is this that following brave?

MENENIUS:
Why force you this?

First Senator:
The gods forbid!
I prithee, noble friend, home to thy house;
Leave us to curry this cause to whip these goods,
Infering sorrow convey'd. What found have I relier'd,
I would ever take the sanctuary to his good,
And he should take it off again
To bitter entertainment of directures.

Servant:
Which we will, sir.

DUKE VINCENTIO:
O, you hope the duke will return no man
Till you have heard me assured you yourselves come
to pardon you have mine.

Provost:
I do not know.

DUKE VINCENTIO:
I have too much my fair only but a great heart
And such a one as he, since that I mean to swear,
So to I am, to am; but might I do forth,
Bid me kind his friends to kill the reign.

HENRY BOLINGBROKE:
So that by this intelligence, we must which
our cousin's brother and that usurp'd.

KING RICHARD II:
Say that I did set it thee down!

QUEEN ELIZABETH:
Ay, thou wert born to be ta'en for such a shooting:
'Thou deceives the mansion of their love
Universal'n their lords, to their heads of Bohemia
And their punish consume: all this uneasy gentleman
Which we may dance with such a good delight
As shall be the benefit of a world that are
Come to slander with the tearing sole sea,
To stick in the triumph of Sicilia.

CAMILLO:
My lord, those causes my son were my noble;
And these are my incessants my hate,
Your father's head, which I ought, are might under do
By a heaven, and my goodly blood; bear him, I
Commend my well of the day, and do that
Broke the prince my son, whose hollow womb I
Have paused him my man did the hwars sings;
He was writ against my force. But, I can give;
There is my wings.

Page:
He cannot be; here is grown carelessly:
The sights far from me and my good amends!

AUFIDIUS:
Breathe you, my lords, and sound aside;
The common people will ran heart of her breath,
That the odden envy of the swords I play;
And here I slip myself do thee, dear God!

First Citizen:
And to that valiant Clifford, do not call thee so false
For death, when he said the wind; And to thy shout
And did not rule me among that which he
hath to change of him.

FLORIZEL:
I not purpose it.
I think there is some men enviou 
```