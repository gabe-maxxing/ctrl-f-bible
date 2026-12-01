% Query resolver: token list -> entities referenced (directly, via alias, or via relation).
% Protocol: read q(Tokens). on stdin, print one line "name1|name2|..." (surface names to look for).
:- initialization(main, main).
:- ensure_loaded(kb).

% lowercase surface name -> entity
surface(Tok, E) :- name(E, N), downcase_atom(N, Tok).

rel_words([great, grandmother], great_grandmother).
rel_words([great, grandfather], great_grandparent).
rel_words([father, in, law], father_in_law).
rel_words([mother, in, law], mother_in_law).
rel_words([favourite, wife], favourite_wife).
rel_words([favorite, wife], favourite_wife).
rel_words([favourite, son], favourite_son).
rel_words([favorite, son], favourite_son).
rel_words([grandmother], grandmother).
rel_words([mother], mother). rel_words([father], father).
rel_words([brother], brother). rel_words([sister], sister).
rel_words([wife], wife). rel_words([husband], husband).
rel_words([son], son). rel_words([cousin], cousin).
rel_words([successor], successor). rel_words([friends], friend). rel_words([friend], friend).

% resolve(Rel, Anchor, Target)
resolve(mother, A, T) :- mother(T, A).
resolve(father, A, T) :- father(T, A).
resolve(brother, A, T) :- brother(T, A).
resolve(sister, A, T) :- sister(T, A).
resolve(wife, A, T) :- wife(T, A).
resolve(husband, A, T) :- husband(T, A).
resolve(son, A, T) :- son(T, A).
resolve(cousin, A, T) :- cousin(T, A).
resolve(grandmother, A, T) :- grandmother(T, A).
resolve(great_grandmother, A, T) :- great_grandmother(T, A).
resolve(great_grandparent, A, T) :- great_grandparent(T, A).
resolve(father_in_law, A, T) :- father_in_law(T, A).
resolve(mother_in_law, A, T) :- mother_in_law(T, A).
resolve(successor, A, T) :- successor(T, A).
resolve(friend, A, T) :- friend(A, T).
resolve(favourite_wife, A, T) :- favourite_wife(A, T).
resolve(favourite_son, A, T) :- favourite_son(A, T).

entity_at(Toks, E, Rest) :- mention(P, E), append(P, Rest, Toks).
entity_at([T|Rest], E, Rest) :- surface(T, E).
entity_at([T|R], E, Rest) :- memberchk(T, [king, queen, prophet]), entity_at(R, E, Rest).

% scan(Tokens, LastEntities, Found)
scan([], _, []).
scan([first, king, of, israel|R], _, [king_saul|F]) :- !, scan(R, [king_saul], F).
scan([king, who, built, the, temple|R], _, [E|F]) :- !, role(E, temple_builder), scan(R, [E], F).
scan([taken, up|R], L, F2) :- !, findall(E, taken_up_alive(E), Es), scan(R, L, F), append(Es, F, F2).
% "REL of ENTITY"
scan(Toks, _, F2) :- rel_words(W, Rel), append(W, [of|R0], Toks), entity_at(R0, A, R), !,
    findall(T, resolve(Rel, A, T), Ts), scan(R, [A], F), append([A|Ts], F, F2).
% "ENTITY s REL"  (possessive)
scan(Toks, _, F2) :- entity_at(Toks, A, [s|R0]), rel_words(W, Rel), append(W, R, R0), !,
    findall(T, resolve(Rel, A, T), Ts), scan(R, [A], F), append([A|Ts], F, F2).
% "his/her REL" -> relation of the last mentioned entity
scan([P|R0], L, F2) :- memberchk(P, [his, her]), rel_words(W, Rel), append(W, R, R0), L \== [], !,
    findall(T, (member(A, L), resolve(Rel, A, T)), Ts), scan(R, L, F), append(Ts, F, F2).
% plain mention (all entities sharing the surface name)
scan(Toks, _, F2) :- findall(E-R, entity_at(Toks, E, R), Hits), Hits = [_-R|_], !,
    findall(E, member(E-_, Hits), Es), scan(R, Es, F), append(Es, F, F2).
scan([_|R], L, F) :- scan(R, L, F).

names_for(Ents, Names) :- findall(N, (member(E, Ents), name(E, N)), Ns), sort(Ns, Names).

main :- repeat, read(T), ( T == end_of_file -> halt ; T = q(Toks),
    ( catch(scan(Toks, [], Ents), _, Ents = []) -> true ; Ents = [] ),
    names_for(Ents, Names), atomic_list_concat(Names, '|', Out), writeln(Out), flush_output, fail ).
