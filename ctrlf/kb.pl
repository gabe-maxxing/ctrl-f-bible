:- encoding(utf8).
% Bible knowledge base for the symbolic retriever.
% Hand-curated by the author from general Bible knowledge (genealogies, renames, roles).
% IMPORTANT: written by the same person who wrote the relational test queries, so this
% is an optimistic condition, not automatic extraction. See paper Sec. "Threats".
%
% name(Entity, SurfaceName): surface names as they occur in the KJV text.

:- discontiguous name/2, father/2, mother/2, sibling/2, spouse/2, successor/2, role/2.

% ---------- people and their surface names (aliases)
name(abraham, 'Abraham'). name(abraham, 'Abram').
name(sarah, 'Sarah').     name(sarah, 'Sarai').
name(isaac, 'Isaac').     name(rebekah, 'Rebekah').
name(jacob, 'Jacob').     name(jacob, 'Israel').
name(esau, 'Esau').       name(esau, 'Edom').
name(rachel, 'Rachel').   name(leah, 'Leah').
name(joseph, 'Joseph').   name(benjamin, 'Benjamin'). name(judah, 'Judah').
name(hagar, 'Hagar').     name(ishmael, 'Ishmael').
name(lot, 'Lot').         name(laban, 'Laban').
name(terah, 'Terah').     name(nahor, 'Nahor').
name(adam, 'Adam'). name(eve, 'Eve'). name(cain, 'Cain'). name(abel, 'Abel'). name(seth, 'Seth').
name(enoch, 'Enoch').     name(methuselah, 'Methuselah'). name(noah, 'Noah').
name(moses, 'Moses').     name(aaron, 'Aaron').   name(miriam, 'Miriam').
name(amram, 'Amram').     name(jochebed, 'Jochebed').
name(zipporah, 'Zipporah'). name(jethro, 'Jethro'). name(jethro, 'Reuel'). name(jethro, 'Raguel').
name(joshua, 'Joshua').   name(joshua, 'Oshea'). name(joshua, 'Jehoshua'). name(nun, 'Nun').
name(caleb, 'Caleb').
name(gideon, 'Gideon').   name(gideon, 'Jerubbaal'). name(gideon, 'Jerubbesheth').
name(samson, 'Samson').   name(manoah, 'Manoah'). name(delilah, 'Delilah').
name(deborah, 'Deborah'). name(barak, 'Barak').
name(ruth, 'Ruth'). name(naomi, 'Naomi'). name(boaz, 'Boaz'). name(obed, 'Obed'). name(jesse, 'Jesse').
name(hannah, 'Hannah'). name(elkanah, 'Elkanah'). name(samuel, 'Samuel'). name(eli, 'Eli').
name(king_saul, 'Saul'). name(kish, 'Kish'). name(jonathan, 'Jonathan'). name(michal, 'Michal').
name(david, 'David'). name(bathsheba, 'Bathsheba'). name(uriah, 'Uriah').
name(solomon, 'Solomon'). name(solomon, 'Jedidiah'). name(absalom, 'Absalom'). name(nathan, 'Nathan').
name(rehoboam, 'Rehoboam'). name(jeroboam, 'Jeroboam').
name(ahab, 'Ahab'). name(jezebel, 'Jezebel'). name(elijah, 'Elijah'). name(elijah, 'Elias').
name(elisha, 'Elisha'). name(elisha, 'Eliseus'). name(naaman, 'Naaman').
name(hezekiah, 'Hezekiah'). name(isaiah, 'Isaiah'). name(isaiah, 'Esaias'). name(jeremiah, 'Jeremiah'). name(jeremiah, 'Jeremy').
name(daniel, 'Daniel'). name(daniel, 'Belteshazzar').
name(hananiah, 'Hananiah'). name(hananiah, 'Shadrach').
name(mishael, 'Mishael').   name(mishael, 'Meshach').
name(azariah, 'Azariah').   name(azariah, 'Abednego').
name(nebuchadnezzar, 'Nebuchadnezzar'). name(belshazzar, 'Belshazzar'). name(darius, 'Darius').
name(esther, 'Esther'). name(esther, 'Hadassah'). name(mordecai, 'Mordecai').
name(abihail, 'Abihail'). name(jair, 'Jair'). name(ahasuerus, 'Ahasuerus'). name(haman, 'Haman').
name(jonah, 'Jonah'). name(jonah, 'Jonas'). name(job, 'Job').
name(jesus, 'Jesus'). name(jesus, 'Christ'). name(mary, 'Mary'). name(joseph_nt, 'Joseph').
name(john_baptist, 'John'). name(zacharias, 'Zacharias'). name(elisabeth, 'Elisabeth').
name(peter, 'Peter'). name(peter, 'Simon'). name(peter, 'Cephas'). name(andrew, 'Andrew').
name(james_z, 'James'). name(john_z, 'John'). name(zebedee, 'Zebedee').
name(matthew, 'Matthew'). name(matthew, 'Levi'). name(thomas, 'Thomas'). name(thomas, 'Didymus').
name(judas, 'Judas'). name(judas, 'Iscariot').
name(paul, 'Paul'). name(paul, 'Saul').
name(barnabas, 'Barnabas'). name(barnabas, 'Joses'). name(timothy, 'Timothy'). name(timothy, 'Timotheus').
name(lazarus, 'Lazarus'). name(martha, 'Martha'). name(mary_bethany, 'Mary').
name(herod, 'Herod'). name(pilate, 'Pilate'). name(zacchaeus, 'Zacchæus').

% ---------- multi-word entity mentions in queries (token lists, lowercase)
mention([john, the, baptist], john_baptist).
mention([john, baptist], john_baptist).
mention([saul, of, tarsus], paul).
mention([simon, peter], peter).
mention([judas, iscariot], judas).

% ---------- family
father(terah, abraham). father(terah, nahor). father(abraham, isaac). father(abraham, ishmael).
mother(sarah, isaac). mother(hagar, ishmael).
father(isaac, jacob). father(isaac, esau). mother(rebekah, jacob). mother(rebekah, esau).
father(jacob, joseph). father(jacob, benjamin). father(jacob, judah).
mother(rachel, joseph). mother(rachel, benjamin). mother(leah, judah).
father(laban, rachel). father(laban, leah).
father(adam, cain). father(adam, abel). father(adam, seth). mother(eve, cain). mother(eve, abel).
father(enoch, methuselah).
father(amram, moses). father(amram, aaron). father(amram, miriam).
mother(jochebed, moses). mother(jochebed, aaron). mother(jochebed, miriam).
father(jethro, zipporah). spouse(moses, zipporah).
father(nun, joshua). father(manoah, samson).
father(boaz, obed). mother(ruth, obed). father(obed, jesse). father(jesse, david).
father(elkanah, samuel). mother(hannah, samuel). spouse(elkanah, hannah).
father(kish, king_saul). father(king_saul, jonathan). father(king_saul, michal).
father(david, solomon). father(david, absalom). mother(bathsheba, solomon).
spouse(uriah, bathsheba). spouse(david, bathsheba). spouse(david, michal).
father(solomon, rehoboam).
spouse(ahab, jezebel).
father(abihail, esther). father(jair, mordecai). sibling(abihail, jair).
father(zacharias, john_baptist). mother(elisabeth, john_baptist). spouse(zacharias, elisabeth).
mother(mary, jesus). spouse(joseph_nt, mary).
sibling(peter, andrew). sibling(james_z, john_z). father(zebedee, james_z). father(zebedee, john_z).
sibling(lazarus, martha). sibling(lazarus, mary_bethany). sibling(martha, mary_bethany).
spouse(abraham, sarah). spouse(isaac, rebekah). spouse(jacob, rachel). spouse(jacob, leah).
spouse(boaz, ruth). spouse(samson, delilah).
in_law(naomi, ruth).

% ---------- roles and successions
successor(joshua, moses). successor(elisha, elijah). successor(solomon, david).
successor(david, king_saul). successor(rehoboam, solomon).
role(king_saul, first_king_of_israel).
role(solomon, temple_builder).
role(david, king). role(solomon, king). role(king_saul, king). role(ahab, king). role(hezekiah, king).
role(esther, queen). role(jezebel, queen).
role(elijah, prophet). role(elisha, prophet). role(isaiah, prophet). role(jeremiah, prophet).
role(daniel, prophet). role(jonah, prophet). role(samuel, prophet). role(nathan, prophet).
role(matthew, tax_collector). role(zacchaeus, tax_collector).
favourite_wife(jacob, rachel). favourite_son(jacob, joseph).
friend(daniel, hananiah). friend(daniel, mishael). friend(daniel, azariah).
friend(david, jonathan).
taken_up_alive(enoch). taken_up_alive(elijah).

% ---------- derived relations
parent(P, C) :- father(P, C) ; mother(P, C).
sib(X, Y) :- sibling(X, Y) ; sibling(Y, X).
sib(X, Y) :- parent(P, X), parent(P, Y), X \== Y.
married(X, Y) :- spouse(X, Y) ; spouse(Y, X).
grandparent(G, C) :- parent(G, P), parent(P, C).
great_grandparent(G, C) :- parent(G, P), grandparent(P, C).
grandmother(G, C) :- grandparent(G, C), \+ father(G, _).
great_grandmother(G, C) :- great_grandparent(G, C), \+ father(G, _).
cousin(X, Y) :- parent(P, X), parent(Q, Y), sib(P, Q), X \== Y.
brother(B, X) :- sib(B, X), \+ mother(B, _), \+ sister_only(B).
sister(S, X) :- sib(S, X), sister_only(S).
sister_only(miriam). sister_only(martha). sister_only(mary_bethany). sister_only(michal). sister_only(leah). sister_only(rachel).
wife(W, H) :- married(H, W), \+ father(W, _), \+ male(W).
husband(H, W) :- married(H, W), \+ mother(H, _), \+ female(H).
female(W) :- mother(W, _) ; sister_only(W) ; role(W, queen) ; member(W, [sarah, rebekah, rachel, leah, hannah, ruth, naomi, bathsheba, jezebel, zipporah, elisabeth, mary, delilah, hagar, eve, esther]).
male(M) :- \+ female(M).
mother_in_law(M, X) :- in_law(M, X).
father_in_law(F, X) :- married(X, S), father(F, S).
son(S, P) :- parent(P, S), male(S).
